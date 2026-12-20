#include "SurfaceSupport.H"
#include "CentroidFit.H"
#include "OutputMask.H"
#include <AMReX_BoxIterator.H>
#include <AMReX_ParallelDescriptor.H>
#include <algorithm>
#include <climits>
#include <cmath>
#include <cstdio>
#include <limits>
#include <map>
#include <numeric>
#include <set>
#include <stdexcept>

namespace lbm3d {
namespace support {
constexpr int stencil_radius_cells = 2;
constexpr int density_ghost_cells = surface_ghost_cells;
static_assert(density_ghost_cells == stencil_radius_cells + 1);

std::vector<int> NeededBoxes(amrex::BoxArray const& boxes,
                             std::vector<SurfelBoxData> const& local_facets) {
  std::vector<int> active(boxes.size(), 0);
  for (SurfelBoxData const& box : local_facets) {
    active[box.box_id] = !box.facets.empty();
  }
  amrex::ParallelDescriptor::ReduceIntMax(active.data(), boxes.size());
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

} // namespace support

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
namespace support {

namespace pd = amrex::ParallelDescriptor;
using Cell = std::array<int, 3>;
using Point = FitPoint;
void CheckRanks(std::string const& message) {
  int rank = pd::MyProc(), owner = message.empty() ? pd::NProcs() : rank;
  pd::ReduceIntMin(owner);
  if (owner == pd::NProcs())
    return;
  char text[1024]{};
  if (rank == owner)
    std::snprintf(text, sizeof(text), "%s", message.c_str());
  pd::Bcast(text, sizeof(text), owner);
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
// cells and the V24 polygon loops needed across this partition boundary.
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
SurfaceStencil MakeTable(amrex::Geometry const& geom,
                         amrex::BoxArray const& boxes, SurfelBoxData const& box,
                         Obstacles const& geometry, std::string const& name,
                         std::string& error, SupportCost& cost,
                         SupportSearch search) {
  SurfaceStencil table;
  if (box.facets.empty())
    return table;
  auto const& valid = boxes[box.box_id];
  Patch patch(valid, boxes, geometry);
  if (patch.extent.numPts() > INT_MAX || box.facets.size() > INT_MAX / 4) {
    error = name + " oversized surface patch";
    return table;
  }
  auto& offsets = std::get<std::vector<int>>(table.offsets);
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
    auto start = offsets.size();
    auto fit = [&](amrex::Box const& candidates) {
      offsets.resize(start);
      points.clear();
      for (amrex::BoxIterator it(candidates); it.ok(); ++it) {
        auto const& iv = it();
        Point delta{iv[0] + .5 - p[0], iv[1] + .5 - p[1], iv[2] + .5 - p[2]};
        if (Dot(delta, f.normal) <= 1.e-10 ||
            !patch.Visible(p, delta, iv, f.subcell_id))
          continue;
        points.push_back(delta);
        offsets.push_back(int(patch.extent.index(iv)));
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

std::vector<SurfaceStencil>
Build(amrex::Geometry const& geom, amrex::BoxArray const& boxes,
      amrex::DistributionMapping const& mapping, OutputMask const& mask,
      int level, std::vector<SurfelBoxData> const& facets,
      std::string const& label, std::vector<SurfelBoxData> const* all_bodies,
      SupportSearch search, std::vector<int> const& needed,
      std::string& error) {
  std::vector<SurfaceStencil> tables;
  auto obstacles =
      GatherObstacles(boxes, mapping, mask, level,
                      all_bodies ? *all_bodies : facets, geom, needed);
  SupportCost cost;
  tables.reserve(facets.size());
  for (auto const& box : facets) {
    tables.push_back(
        MakeTable(geom, boxes, box, obstacles, label, error, cost, search));
    if (!error.empty())
      break;
  }
  if (cost.expanded)
    std::fprintf(stderr, "FWH_EXTEND rank=%d %s radius3=%lld max_l1=%.12g\n",
                 pd::MyProc(), label.c_str(), cost.expanded, cost.norm);
  return tables;
}

bool Precompute(amrex::Geometry const& geom, amrex::BoxArray const& boxes,
                amrex::DistributionMapping const& mapping, int level,
                std::vector<SurfelBoxData> const& facets,
                std::vector<SurfaceStencil>& tables) {
  auto needed = NeededBoxes(boxes, facets);
  if (std::none_of(needed.begin(), needed.end(), [](int n) { return n; }))
    return false;
  OutputMask mask;
  mask.AddLevel(level, geom, boxes, facets);
  std::string error;
  tables = Build(geom, boxes, mapping, mask, level, facets, "native surface",
                 nullptr, SupportSearch::Standard, needed, error);
  int failed = !error.empty();
  pd::ReduceIntMax(failed);
  if (failed && !error.empty())
    std::fprintf(stderr, "Native surface output unavailable: %s\n",
                 error.c_str());
  return !failed;
}
} // namespace support
} // namespace lbm3d
