#include "CentroidFit.H"
#include "SurfelSampler.H"
#include "OutputMask.H"
#include <AMReX_BLProfiler.H>

#include <PhysicalPopulations.H>
#include <LBM3D.H>

#include <AMReX.H>
#include <AMReX_BoxArray.H>
#include <AMReX_BoxList.H>
#include <AMReX_DistributionMapping.H>
#include <AMReX_Gpu.H>
#include <AMReX_GpuContainers.H>
#include <AMReX_GpuLaunch.H>
#include <AMReX_MFIter.H>
#include <AMReX_Math.H>
#include <AMReX_MultiFab.H>
#include <AMReX_ParallelDescriptor.H>

#include <AMReX_BoxIterator.H>
#include <numeric>
#include <set>
#include <cstdio>
#include <stdexcept>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <limits>
#include <string>
#include <utility>
#include <vector>

namespace lbm3d {

struct MomentGrid {
  amrex::BoxArray patches;
  amrex::DistributionMapping mapping;
  std::vector<int> selected_to_original, original_to_selected;
};

struct DeviceCentroids {
  amrex::Gpu::DeviceVector<std::size_t> starts;
  amrex::Gpu::DeviceVector<int> offsets;
  amrex::Gpu::DeviceVector<double> weights;
  void Load(CentroidTable const& table, amrex::GrowthStrategy growth) {
    auto upload = [growth](auto const& src, auto& dst) {
      dst.resize(src.size(), growth);
      amrex::Gpu::copy(amrex::Gpu::hostToDevice, src.begin(), src.end(),
                       dst.begin());
    };
    upload(table.starts, starts);
    upload(table.offsets, offsets);
    upload(table.weights, weights);
  }
};

struct MomentFrame::Storage {
  amrex::MultiFab field;
  std::shared_ptr<MomentGrid const> grid;
  LBM3D const* owner = nullptr;
  int step = -1;
  OutputMask const* mask = nullptr;
  int level = -1;
  std::vector<std::size_t> starts;
  amrex::Gpu::DeviceVector<amrex::Long> excluded;
  DeviceCentroids staging;
  amrex::Gpu::DeviceVector<double> device;
  amrex::Gpu::PinnedVector<double> host;
  std::vector<double> samples;
};
MomentFrame::MomentFrame() : storage(std::make_unique<Storage>()) {}
MomentFrame::~MomentFrame() = default;
void MomentFrame::Begin() { storage->owner = nullptr; }

namespace {

constexpr int stencil_radius_cells = 2;
constexpr int density_ghost_cells = surface_ghost_cells;
static_assert(density_ghost_cells == stencil_radius_cells + 1);

std::vector<int> NeededBoxes(amrex::BoxArray const& boxes,
                             std::vector<SurfelBoxData> const& local_facets) {
  std::vector<int> active(boxes.size(), 0);
  for (SurfelBoxData const& box : local_facets) {
    active[box.box_id] = !box.facets.empty();
  }
  int const status =
      MPI_Allreduce(MPI_IN_PLACE, active.data(), boxes.size(), MPI_INT, MPI_MAX,
                    amrex::ParallelDescriptor::Communicator());
  AMREX_ALWAYS_ASSERT_WITH_MESSAGE(status == MPI_SUCCESS,
                                   "MPI_Allreduce failed for Surfel boxes.");
  std::vector<int> needed(boxes.size(), 0);
  for (int box_id = 0; box_id < boxes.size(); ++box_id) {
    if (!active[box_id]) {
      continue;
    }
    amrex::Box search = boxes[box_id];
    search.grow(density_ghost_cells);
    std::vector<std::pair<int, amrex::Box>> intersections;
    boxes.intersections(search, intersections);
    for (auto const& intersection : intersections) {
      needed[intersection.first] = 1;
    }
  }
  return needed;
}

// Convert valid-box indices to offsets in the grown density component once.
// The device list lives through all MFIter streams and the halo exchange.
void BindShell(MomentFrame::Storage& work,
               std::shared_ptr<MomentGrid const> const& grid,
               OutputMask const& mask, int level, int components) {
  if (work.grid == grid && work.mask == &mask && work.level == level &&
      work.field.nComp() == components)
    return;
  work.field.clear();
  work.field.define(grid->patches, grid->mapping, components,
                    density_ghost_cells);
  std::vector<amrex::Long> offsets;
  work.starts.assign(1, 0);
  for (int patch : work.field.IndexArray()) {
    auto const id = grid->selected_to_original[patch];
    auto const& valid = grid->patches[patch];
    auto const grown = amrex::grow(valid, density_ghost_cells);
    for (auto const& entry : mask.Entries(level, id))
      offsets.push_back(grown.index(valid.atOffset(entry.offset)));
    work.starts.push_back(offsets.size());
  }
  work.excluded.resize(offsets.size(), amrex::GrowthStrategy::Exact);
  amrex::Gpu::copy(amrex::Gpu::hostToDevice, offsets.begin(), offsets.end(),
                   work.excluded.begin());
  work.grid = grid;
  work.mask = &mask;
  work.level = level;
}

template <int N, class Source>
void FillMomentShell(Source const& solver, OutputMask const& mask,
                     int finest_level, SurfaceSamplingPlan const& plan,
                     MomentCost& cost, MomentFrame::Storage& work) {
  double start = MPI_Wtime();
  constexpr bool direct = std::is_same_v<Source, amrex::MultiFab>;
  auto const& distribution = [&]() -> auto const& {
    if constexpr (direct)
      return solver;
    else
      return solver.DistributionState();
  }();
  BindShell(work, plan.grid, mask, finest_level, N);
  auto const& selected_to_original = plan.grid->selected_to_original;
  auto& rho = work.field;
  rho.setVal(std::numeric_limits<double>::quiet_NaN());
  auto const physical = [&]() {
    if constexpr (direct)
      return nullptr;
    else
      return solver.MakePhysicalPopulationReader();
  }();
  auto const original_arrays = distribution.const_arrays();
  for (amrex::MFIter mfi(rho, false); mfi.isValid(); ++mfi) {
    int const original_box = selected_to_original[mfi.index()];
    int const original_local_box = distribution.localindex(original_box);
    auto const field = original_arrays[original_local_box];
    auto const output = rho[mfi].array();
    if constexpr (direct) {
      amrex::ParallelFor(mfi.validbox(),
                         [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept {
                           for (int n = 0; n < N; ++n)
                             output(i, j, k, n) = field(i, j, k, n);
                         });
    } else {
      amrex::ParallelFor(mfi.validbox(), [=] AMREX_GPU_DEVICE(int i, int j,
                                                              int k) noexcept {
        auto const m = physical.ReadMoments(field, original_local_box, i, j, k);
        output(i, j, k) = m.rho;
        if constexpr (N == 4) {
          output(i, j, k, 1) = m.ux;
          output(i, j, k, 2) = m.uy;
          output(i, j, k, 3) = m.uz;
        }
      });
    }
    auto const local = mfi.LocalIndex();
    auto const start = work.starts[local];
    auto const count = work.starts[local + 1] - start;
    if (count) {
      auto const* offsets = work.excluded.data() + start;
      auto* values = rho[mfi].dataPtr();
      double const invalid = std::numeric_limits<double>::quiet_NaN();
      amrex::ParallelFor(count,
                         [=] AMREX_GPU_DEVICE(std::size_t index) noexcept {
                           values[offsets[index]] = invalid;
                         });
    }
  }
  double halo = MPI_Wtime();
  rho.FillBoundary();
  cost.shell += halo - start;
  cost.halo += MPI_Wtime() - halo;
}

} // namespace

// Signed projected triangle areas integrate the exported polygon, including
// concave facets. Work relative to a local origin to avoid cancellation.
std::array<double, 3> FacetCentroid(SurfelFacetData const& facet,
                                    double* area) {
  auto const& points = facet.vertices;
  AMREX_ALWAYS_ASSERT(points.size() >= 3);
  // Non-coplanar polygons need the same fan under cyclic shifts and
  // reflection. The vertex mean is only its anchor, not the sample point.
  std::array<double, 3> origin{};
  for (auto const& point : points)
    for (int d = 0; d < 3; ++d)
      origin[d] += point[d];
  for (auto& component : origin)
    component /= static_cast<double>(points.size());
  std::array<double, 3> moment{};
  double area_sum = 0.;
  for (std::size_t i = 0; i < points.size(); ++i) {
    std::array<double, 3> a{}, b{};
    for (int d = 0; d < 3; ++d) {
      a[d] = points[i][d] - origin[d];
      b[d] = points[(i + 1) % points.size()][d] - origin[d];
    }
    double area = 0.;
    for (int d = 0; d < 3; ++d) {
      int const j = (d + 1) % 3;
      int const k = (d + 2) % 3;
      area += facet.normal[d] * (a[j] * b[k] - a[k] * b[j]);
    }
    area_sum += area;
    for (int d = 0; d < 3; ++d)
      moment[d] += area * (a[d] + b[d]);
  }
  AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
      std::isfinite(area_sum) && area_sum != 0.,
      "EB2 facet has zero or invalid projected area.");
  for (int d = 0; d < 3; ++d)
    moment[d] = origin[d] + moment[d] / (3. * area_sum);
  if (area)
    *area = 0.5 * area_sum;
  return moment;
}
namespace {

namespace pd = amrex::ParallelDescriptor;
using Cell = std::array<int, 3>;
using Point = FitPoint;
void CheckRanks(std::string const& message) {
  int rank = pd::MyProc(), owner = message.empty() ? pd::NProcs() : rank;
  auto comm = pd::Communicator();
  BL_MPI_REQUIRE(
      MPI_Allreduce(MPI_IN_PLACE, &owner, 1, MPI_INT, MPI_MIN, comm));
  if (owner == pd::NProcs())
    return;
  char text[1024]{};
  if (rank == owner)
    std::snprintf(text, sizeof(text), "%s", message.c_str());
  BL_MPI_REQUIRE(MPI_Bcast(text, sizeof(text), MPI_CHAR, owner, comm));
  throw std::runtime_error("Surfel centroid reconstruction failed rank=" +
                           std::to_string(owner) + " " + text);
}

Point Difference(Point const& a, Point const& b) {
  return {a[0] - b[0], a[1] - b[1], a[2] - b[2]};
}
double Dot(Point const& a, Point const& b) {
  return a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
}
Point Cross(Point const& a, Point const& b) {
  return {a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2],
          a[0] * b[1] - a[1] * b[0]};
}
struct Triangle {
  std::uint64_t facet;
  Point a, edge1, edge2;
  bool Blocks(Point const& p, Point const& ray) const {
    auto h = Cross(ray, edge2);
    double det = Dot(edge1, h);
    constexpr double eps = 1.e-10;
    if (std::abs(det) <= 1.e-14 * std::sqrt(Dot(edge1, edge1) * Dot(h, h)))
      return false;
    auto s = Difference(p, a);
    double u = Dot(s, h) / det;
    if (u < -eps || u > 1 + eps)
      return false;
    auto q = Cross(s, edge1);
    double v = Dot(ray, q) / det;
    if (v < -eps || u + v > 1 + eps)
      return false;
    double t = Dot(edge2, q) / det;
    return t > eps && t <= 1 + eps;
  }
};
struct Obstacle {
  bool solid = false;
  std::vector<Triangle> triangles;
};
using Obstacles = std::map<Cell, Obstacle>;

// EB2 fine-grid aperture arrays are transient. Exchange only nonregular
// cells and the V23 polygon loops needed across this partition boundary.
// All bodies occlude rays even when only one surface was requested.
Obstacles GatherObstacles(amrex::BoxArray const& boxes,
                          amrex::DistributionMapping const& mapping,
                          OutputMask const& mask, int level,
                          std::vector<SurfelBoxData> const& all,
                          amrex::Geometry const& geom,
                          std::vector<int> const& needed) {
  int n = pd::NProcs();
  auto comm = pd::Communicator();
  std::vector<std::vector<double>> packets(n);
  std::vector<std::pair<int, amrex::Box>> overlap;
  auto send = [&](Cell const& cell, int kind, std::vector<Point> const* verts,
                  std::uint64_t facet = 0) {
    amrex::IntVect iv(cell);
    auto region = amrex::grow(amrex::Box(iv, iv), density_ghost_cells);
    overlap.clear();
    boxes.intersections(region, overlap);
    std::set<int> ranks;
    for (auto const& item : overlap)
      if (needed[item.first])
        ranks.insert(mapping[item.first]);
    for (int dest : ranks) {
      auto& packet = packets[dest];
      for (int i : cell)
        packet.push_back(i);
      packet.push_back(kind);
      if (verts) {
        packet.push_back(double(facet >> 32));
        packet.push_back(double(facet & 0xffffffffULL));
        for (auto const& v : *verts)
          for (int d = 0; d < 3; ++d)
            packet.push_back((v[d] - geom.ProbLo(d)) / geom.CellSize(d) +
                             geom.Domain().smallEnd(d));
      }
    }
  };
  for (int i = 0; i < boxes.size(); ++i)
    if (needed[i] && mapping[i] == pd::MyProc()) {
      for (auto const& entry : mask.Entries(level, i)) {
        auto c = boxes[i].atOffset(entry.offset);
        send({c[0], c[1], c[2]}, entry.fraction == 0 ? -1 : 0, nullptr);
      }
    }
  for (auto const& box : all)
    if (needed[box.box_id])
      for (auto const& f : box.facets)
        send(f.surfel_cell, int(f.vertices.size()), &f.vertices, f.subcell_id);
  std::vector<int> in(n), out(n), from(n), to(n);
  size_t total = 0;
  for (auto const& p : packets)
    total += p.size();
  CheckRanks(total > INT_MAX ? "geometry halo send exceeds MPI count" : "");
  std::vector<double> data;
  data.reserve(total);
  for (int r = 0; r < n; ++r) {
    out[r] = int(packets[r].size());
    from[r] = int(data.size());
    data.insert(data.end(), packets[r].begin(), packets[r].end());
  }
  packets.clear();
  BL_MPI_REQUIRE(
      MPI_Alltoall(out.data(), 1, MPI_INT, in.data(), 1, MPI_INT, comm));
  total = std::accumulate(in.begin(), in.end(), size_t(0));
  CheckRanks(total > INT_MAX ? "geometry halo receive exceeds MPI count" : "");
  std::exclusive_scan(in.begin(), in.end(), to.begin(), 0);
  std::vector<double> recv(total);
  BL_MPI_REQUIRE(MPI_Alltoallv(data.data(), out.data(), from.data(), MPI_DOUBLE,
                               recv.data(), in.data(), to.data(), MPI_DOUBLE,
                               comm));
  Obstacles result;
  for (size_t i = 0; i < total;) {
    Cell key{int(recv[i]), int(recv[i + 1]), int(recv[i + 2])};
    int k = int(recv[i + 3]);
    i += 4;
    auto& cell = result[key];
    if (k <= 0) {
      cell.solid |= k < 0;
      continue;
    }
    auto facet = (std::uint64_t(recv[i]) << 32) | std::uint64_t(recv[i + 1]);
    i += 2;
    auto vertex = [&](int v) {
      auto j = i + 3 * v;
      return Point{recv[j], recv[j + 1], recv[j + 2]};
    };
    Point a{};
    for (int v = 0; v < k; ++v)
      for (int d = 0; d < 3; ++d)
        a[d] += vertex(v)[d] / k;
    for (int v = 0; v < k; ++v)
      cell.triangles.push_back({facet, a, Difference(vertex(v), a),
                                Difference(vertex((v + 1) % k), a)});
    i += 3 * k;
  }
  return result;
}

struct Patch {
  amrex::Box extent;
  std::vector<Obstacle const*> blocks;
  Obstacle missing{true, {}};
  Patch(amrex::Box const& box, amrex::BoxArray const& boxes,
        Obstacles const& obstacles)
      : extent(amrex::grow(box, density_ghost_cells)),
        blocks(extent.numPts(), &missing) {
    std::vector<std::pair<int, amrex::Box>> valid;
    boxes.intersections(extent, valid);
    for (auto const& item : valid) {
      for (amrex::BoxIterator it(item.second); it.ok(); ++it) {
        auto iv = it();
        auto pos = obstacles.find({iv[0], iv[1], iv[2]});
        blocks[extent.index(iv)] =
            pos == obstacles.end() ? nullptr : &pos->second;
      }
    }
  }
  bool Visible(Point const& source, Point const& direction,
               amrex::IntVect const& end, std::uint64_t origin) const {
    if (blocks[extent.index(end)])
      return false;
    amrex::IntVect lo = end, hi = end;
    for (int d = 0; d < 3; ++d) {
      int c = int(std::floor(source[d]));
      lo[d] = std::min(c, end[d]);
      hi[d] = std::max(c, end[d]);
    }
    for (amrex::BoxIterator it(amrex::Box(lo, hi)); it.ok(); ++it) {
      auto const& iv = it();
      auto cell = blocks[extent.index(iv)];
      if (!cell)
        continue;
      double enter = 0, exit = 1;
      for (int d = 0; d < 3; ++d) {
        if (direction[d] == 0)
          continue;
        double a = (iv[d] - source[d]) / direction[d],
               b = (iv[d] + 1 - source[d]) / direction[d];
        if (a > b)
          std::swap(a, b);
        enter = std::max(enter, a);
        exit = std::min(exit, b);
      }
      if (exit <= enter + 1.e-12)
        continue;
      if (cell->solid || cell->triangles.empty())
        return false;
      for (auto const& tri : cell->triangles)
        // A projected centroid can sit behind its own nonplanar fan.
        if (tri.facet != origin && tri.Blocks(source, direction))
          return false;
    }
    return true;
  }
};
std::string Location(std::string const& name, SurfelBoxData const& box,
                     SurfelFacetData const& f) {
  auto const& c = f.surfel_cell;
  return name + " box=" + std::to_string(box.box_id) +
         " subcell=" + std::to_string(f.subcell_id) + " cell=(" +
         std::to_string(c[0]) + "," + std::to_string(c[1]) + "," +
         std::to_string(c[2]) + ")";
}
struct SupportCost {
  long long expanded = 0;
  double norm = 0.;
};
CentroidTable MakeTable(amrex::Geometry const& geom,
                        amrex::BoxArray const& boxes, SurfelBoxData const& box,
                        Obstacles const& geometry, std::string const& name,
                        std::string& error, SupportCost& cost,
                        SupportSearch search) {
  CentroidTable table;
  if (box.facets.empty())
    return table;
  auto const& valid = boxes[box.box_id];
  Patch patch(valid, boxes, geometry);
  if (patch.extent.numPts() > INT_MAX || box.facets.size() > INT_MAX / 4) {
    error = name + " oversized surface patch";
    return table;
  }
  std::vector<Point> points;
  std::vector<double> weights;
  for (auto const& f : box.facets) {
    auto p = FacetCentroid(f);
    amrex::IntVect lo, hi;
    for (int d = 0; d < 3; ++d) {
      p[d] = (p[d] - geom.ProbLo(d)) / geom.CellSize(d) +
             geom.Domain().smallEnd(d);
      double tol = 16 * std::numeric_limits<double>::epsilon() *
                   std::max({1., std::abs(p[d]),
                             std::abs(geom.ProbLo(d)) / geom.CellSize(d)});
      if (!std::isfinite(p[d]) || !(tol < .5) ||
          p[d] < f.surfel_cell[d] - tol || p[d] > f.surfel_cell[d] + 1 + tol ||
          !valid.contains(amrex::IntVect(f.surfel_cell))) {
        error = Location(name, box, f) + " invalid centroid";
        return table;
      }
      lo[d] = int(std::ceil(p[d] - tol)) - 1 - stencil_radius_cells;
      hi[d] = int(std::floor(p[d] + tol)) + stencil_radius_cells;
    }
    auto start = table.offsets.size();
    auto fit = [&](amrex::Box const& candidates) {
      table.offsets.resize(start);
      points.clear();
      for (amrex::BoxIterator it(candidates); it.ok(); ++it) {
        auto const& iv = it();
        Point delta{iv[0] + .5 - p[0], iv[1] + .5 - p[1], iv[2] + .5 - p[2]};
        if (Dot(delta, f.normal) <= 1.e-10 ||
            !patch.Visible(p, delta, iv, f.subcell_id))
          continue;
        points.push_back(delta);
        table.offsets.push_back(int(patch.extent.index(iv)));
      }
      return AffineWeights(points, weights);
    };
    // Retry only rank-deficient fits in the existing three-cell halo.
    // Keep the same visibility test and the original target centroid.
    bool valid_fit = fit(amrex::Box(lo, hi));
    if (!valid_fit && search == SupportSearch::VisibleThreeCellRetry) {
      auto center = amrex::IntVect(f.surfel_cell);
      valid_fit =
          fit(amrex::grow(amrex::Box(center, center), density_ghost_cells));
      if (valid_fit) {
        double norm = 0.;
        for (double value : weights)
          norm += std::abs(value);
        ++cost.expanded;
        cost.norm = std::max(cost.norm, norm);
      }
    }
    if (!valid_fit) {
      error = Location(name, box, f) +
              " insufficient visible affine support count=" +
              std::to_string(points.size());
      return table;
    }
    table.weights.insert(table.weights.end(), weights.begin(), weights.end());
    table.starts.push_back(table.weights.size());
  }
  return table;
}

} // namespace

std::size_t CacheCentroids(SurfaceSamplingPlan& plan, std::size_t budget) {
  std::size_t used = 0;
  for (auto& t : plan.tables) {
    auto bytes = t.starts.size() * sizeof(std::size_t) +
                 t.offsets.size() * sizeof(int) +
                 t.weights.size() * sizeof(double);
    if (t.resident || t.weights.empty() || bytes > budget - used)
      continue;
    auto table = std::make_shared<DeviceCentroids>();
    // Static device capacities must fit the declared CSR budget.
    table->Load(t, amrex::GrowthStrategy::Exact);
    t.resident = std::move(table);
    // Upload is synchronous. Release the host CSR only for resident tables.
    decltype(t.starts){}.swap(t.starts);
    decltype(t.offsets){}.swap(t.offsets);
    decltype(t.weights){}.swap(t.weights);
    used += bytes;
  }
  return used;
}

namespace {
template <int N>
void SampleCentroids(amrex::MultiFab const& density, int selected,
                     CentroidTable const& table, SurfelBoxData const& box,
                     std::string const& name, std::string& error,
                     MomentFrame::Storage& work, double* result) {
  int n = int(box.facets.size());
  if (!table.resident)
    work.staging.Load(table, amrex::GrowthStrategy::Poisson);
  auto const& device_table = table.resident ? *table.resident : work.staging;
  auto const* s = device_table.starts.data();
  auto const* o = device_table.offsets.data();
  auto const* w = device_table.weights.data();
  auto const& fab = density[selected];
  auto const* field = fab.dataPtr();
  auto stride = fab.box().numPts();
  auto& device = work.device;
  device.resize(N * n);
  auto* out = device.data();
  amrex::ParallelFor(n, [=] AMREX_GPU_DEVICE(int i) noexcept {
    int bad =
        ApplyCentroid<N>(out + N * i, field, stride, o, w, s[i], s[i + 1]);
    if (bad >= 0) {
      out[N * i] = -double(bad + 1);
    } else if (!(out[N * i] > 0)) {
      out[N * i] = 0;
    }
  });
  auto& host = work.host;
  host.resize(device.size());
  amrex::Gpu::copy(amrex::Gpu::deviceToHost, device.begin(), device.end(),
                   host.begin());
  // Gpu::copy above blocks until the host range is ready.
  for (int i = 0; i < n && error.empty(); ++i) {
    if (host[N * i] < 0) {
      auto iv = fab.box().atOffset(int(-host[N * i]) - 1);
      error = Location(name, box, box.facets[i]) + " invalid fluid support (" +
              std::to_string(iv[0]) + "," + std::to_string(iv[1]) + "," +
              std::to_string(iv[2]) + ")";
    } else {
      for (int c = 0; c < N; ++c)
        if (!std::isfinite(host[N * i + c]) || (!c && host[N * i] <= 0))
          error = Location(name, box, box.facets[i]) +
                  " invalid reconstructed field";
    }
  }
  std::copy(host.begin(), host.end(), result);
}
} // namespace

static std::shared_ptr<MomentGrid const>
MakeGrid(std::vector<int> const& needed, amrex::BoxArray const& boxes,
         amrex::DistributionMapping const& mapping) {
  auto grid = std::make_shared<MomentGrid>();
  amrex::BoxList selected;
  amrex::Vector<int> owners;
  grid->original_to_selected.assign(boxes.size(), -1);
  for (int i = 0; i < boxes.size(); ++i)
    if (needed[i]) {
      grid->original_to_selected[i] = int(owners.size());
      grid->selected_to_original.push_back(i);
      selected.push_back(boxes[i]);
      owners.push_back(mapping[i]);
    }
  grid->patches = amrex::BoxArray(std::move(selected));
  grid->mapping = amrex::DistributionMapping(std::move(owners));
  return grid;
}

void ShareMomentGrid(std::vector<SurfaceSamplingPlan*> const& plans,
                     amrex::BoxArray const& boxes,
                     amrex::DistributionMapping const& mapping) {
  if (plans.size() < 2)
    return;
  std::vector<int> needed(boxes.size());
  for (auto plan : plans)
    for (int i : plan->grid->selected_to_original)
      needed[i] = 1;
  auto grid = MakeGrid(needed, boxes, mapping);
  for (auto plan : plans)
    plan->grid = grid;
}

SurfaceSamplingPlan MakeSurfaceSamplingPlan(
    amrex::Geometry const& geom, amrex::BoxArray const& boxes,
    amrex::DistributionMapping const& mapping, OutputMask const& mask,
    int level, std::vector<SurfelBoxData> facets, std::string label,
    std::vector<SurfelBoxData> const* all_bodies, SupportSearch search) {
  SurfaceSamplingPlan plan;
  plan.label = std::move(label) + " level=" + std::to_string(level);
  plan.facets = std::move(facets);
  auto needed = NeededBoxes(boxes, plan.facets);
  plan.grid = MakeGrid(needed, boxes, mapping);
  auto obstacles =
      GatherObstacles(boxes, mapping, mask, level,
                      all_bodies ? *all_bodies : plan.facets, geom, needed);
  std::string error;
  SupportCost cost;
  plan.tables.reserve(plan.facets.size());
  for (auto const& box : plan.facets) {
    plan.local_facets += box.facets.size();
    plan.tables.push_back(MakeTable(geom, boxes, box, obstacles, plan.label,
                                    error, cost, search));
    if (!error.empty())
      break;
  }
  CheckRanks(error);
  if (cost.expanded)
    std::fprintf(stderr, "FWH_EXTEND rank=%d %s radius3=%lld max_l1=%.12g\n",
                 pd::MyProc(), plan.label.c_str(), cost.expanded, cost.norm);
  return plan;
}

template <int N>
static std::span<double const>
SampleFields(int step, MomentFrame::Storage& work,
             SurfaceSamplingPlan const& plan, MomentCost& cost) {
  double start = MPI_Wtime();
  auto const& local = plan.facets;
  auto& samples = work.samples;
  std::string error;
  samples.resize(N * plan.local_facets);
  std::size_t offset = 0;
  for (std::size_t i = 0; i < local.size(); ++i) {
    if (local[i].facets.empty())
      continue;
    int patch = plan.grid->original_to_selected[local[i].box_id];
    SampleCentroids<N>(work.field, patch, plan.tables[i], local[i], plan.label,
                       error, work, samples.data() + offset);
    offset += N * local[i].facets.size();
  }
  AMREX_ALWAYS_ASSERT(offset == samples.size());
  if (!error.empty())
    error += " step=" + std::to_string(step);
  CheckRanks(error);
  cost.reconstruction += MPI_Wtime() - start;
  return samples;
}
std::span<double const> SampleSurfaceDensity(LBM3D const& finest,
                                             OutputMask const& mask, int level,
                                             SurfaceSamplingPlan const& plan,
                                             MomentFrame& frame) {
  MomentCost cost;
  BL_PROFILE("LBM.SampleSurfaceDensity");
  frame.Begin();
  FillMomentShell<1>(finest, mask, level, plan, cost, *frame.storage);
  return SampleFields<1>(finest.Step(), *frame.storage, plan, cost);
}
std::span<double const> SampleRegionMoments(
    amrex::MultiFab const& moments, int step, OutputMask const& mask, int level,
    SurfaceSamplingPlan const& plan, MomentCost& cost, MomentFrame& frame) {
  frame.Begin();
  FillMomentShell<4>(moments, mask, level, plan, cost, *frame.storage);
  return SampleFields<4>(step, *frame.storage, plan, cost);
}
std::span<double const> SampleSurfaceMoments(LBM3D const& finest,
                                             OutputMask const& mask, int level,
                                             SurfaceSamplingPlan const& plan,
                                             MomentCost& cost,
                                             MomentFrame& frame) {
  BL_PROFILE("LBM.SampleSurfaceMoments");
  auto& work = *frame.storage;
  // Equal global selections take the same branch on every rank, including
  // ranks with no local facets. Only the current frame may skip a fill.
  if (work.owner != &finest || work.step != finest.Step() ||
      work.grid != plan.grid || work.mask != &mask || work.level != level) {
    FillMomentShell<4>(finest, mask, level, plan, cost, work);
    work.owner = &finest;
    work.step = finest.Step();
  }
  return SampleFields<4>(finest.Step(), work, plan, cost);
}
} // namespace lbm3d
