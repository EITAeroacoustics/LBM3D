#include "PressurePlan.H"
#include "CurvedWall.H"
#include "IncidentReturn.H"
#include <GridQuery.H>
#include <MpiProfile.H>
#include <AMReX_Print.H>
#include <map>

namespace lbm3d::ibm::detail {
namespace {
using Cell = WallReturn::Cell;
using Point = WallReturn::Point;
using incident::Dot;
namespace pd = amrex::ParallelDescriptor;

struct Patch {
  Point center{}, normal{};
  int mask = 0;
};
template <class Visit> void Neighborhood(Cell const& c, Visit visit) {
  for (int i = -1; i <= 1; ++i)
    for (int j = -1; j <= 1; ++j)
      for (int k = -1; k <= 1; ++k)
        visit(Cell{c[0] + i, c[1] + j, c[2] + k});
}

// Retain lexicographic order, irrespective of grid boxes and peer order.
// Center differences are computed in lattice units without the MPI-reduced
// torque origin. A partition must not change the pressure response.
double Stencil(Cell const& c, std::map<Cell, Patch> const& geometry,
               FaceMasks const& masks, double h, std::vector<Cell>& neighbors,
               std::vector<WallGradient>& output) {
  auto const& ref = geometry.at(c);
  auto const& n = ref.normal;
  Point e = std::abs(n[0]) < .8 ? Point{1, 0, 0} : Point{0, 1, 0};
  double const dn = Dot(e, n);
  for (int d = 0; d < 3; ++d)
    e[d] -= dn * n[d];
  double const len = std::sqrt(Dot(e, e));
  for (auto& v : e)
    v /= len;
  Point const b{n[1] * e[2] - n[2] * e[1], n[2] * e[0] - n[0] * e[2],
                n[0] * e[1] - n[1] * e[0]};

  struct Entry {
    Cell cell;
    double x, y;
  };
  std::vector<Entry> entries;
  double xx = 0., xy = 0., yy = 0.;
  Neighborhood(c, [&](Cell const& other) {
    auto const& near = geometry.at(other);
    if (other == c || Dot(n, near.normal) <= 0 || !Reachable(c, other, masks))
      return;
    Point r{};
    for (int d = 0; d < 3; ++d)
      r[d] = other[d] - c[d] + (near.center[d] - ref.center[d]) / h;
    double const x = Dot(e, r), y = Dot(b, r);
    entries.push_back({other, x, y});
    xx += x * x;
    xy += x * y;
    yy += y * y;
  });
  double const det = xx * yy - xy * xy;
  if (!(det > 1.e-12 * (xx + yy) * (xx + yy)))
    amrex::Abort("Degenerate PGE tangent stencil at EB2 cell (" +
                 std::to_string(c[0]) + "," + std::to_string(c[1]) + "," +
                 std::to_string(c[2]) + ").");
  Point gx{}, gy{};
  for (auto const& a : entries) {
    Point v{};
    for (int d = 0; d < 3; ++d) {
      v[d] =
          ((yy * a.x - xy * a.y) * e[d] + (xx * a.y - xy * a.x) * b[d]) / det;
      gx[d] += a.x * v[d];
      gy[d] += a.y * v[d];
    }
    neighbors.push_back(a.cell);
    output.push_back({0, v});
  }
  double error = 0.;
  for (int d = 0; d < 3; ++d)
    error = std::max(error,
                     std::max(std::abs(e[d] - gx[d]), std::abs(b[d] - gy[d])));
  return error;
}

std::vector<int> GatherGeometry(std::map<Cell, Patch>& geometry,
                                std::vector<Cell>& asked,
                                std::vector<case_io::EbBlock> const& blocks,
                                std::vector<SurfelBoxData> const& fluid,
                                grid::CellLookup& lookup,
                                amrex::DistributionMapping const& mapping) {
  std::map<Cell, Patch> local;
  for (auto const& box : fluid)
    for (auto const& c : box.fluid_cells)
      local.try_emplace(c.cell);
  for (auto const& box : blocks)
    for (auto const& p : box.boundaries) {
      auto& g = local.at(p.cell);
      g.center = p.centroid;
      g.normal = p.normal;
      for (int i = 0; i < 6; ++i)
        if (p.aperture[i] > 0)
          g.mask |= 1 << i;
    }
  auto describe = [&](Cell const& cell) {
    auto it = local.find(cell);
    return it == local.end() ? Patch{{}, {}, 127} : it->second;
  };
  RankedRecords<Cell> requests;
  for (auto& [cell, g] : geometry) {
    int const box = lookup.Find(cell);
    if (box < 0)
      continue;
    if (mapping[box] == pd::MyProc())
      g = describe(cell);
    else
      requests.emplace_back(mapping[box], cell);
  }
  auto to = GroupByRank(std::move(requests), asked);
  auto const from = ReceiveOffsets(to, "PGE geometry halo overflow.");
  auto const queries = ExchangePayload(asked, to, from);
  std::vector<Patch> answers;
  answers.reserve(queries.size());
  for (auto const& cell : queries)
    answers.push_back(describe(cell));
  auto const reply = ExchangePayload(answers, from, to);
  for (std::size_t k = 0; k < asked.size(); ++k)
    geometry.at(asked[k]) = reply[k];
  return to;
}

// Geometry is already unique and ordered by cell within each AMReX rank.
// Compact each segment in place, consuming its old end before replacing it.
void SelectDensities(std::vector<Cell>& asked, std::vector<int>& offsets,
                     std::vector<Cell> const& neighbors,
                     std::vector<WallGradient>& terms) {
  std::map<Cell, int> slots;
  for (auto const& cell : neighbors)
    slots.try_emplace(cell, 0);
  int read = 0, kept = 0;
  for (int& end : offsets) {
    for (; read < end; ++read) {
      auto it = slots.find(asked[read]);
      if (it != slots.end()) {
        it->second = -1 - kept;
        asked[kept++] = asked[read];
      }
    }
    end = kept;
  }
  asked.resize(kept);
  // Bind resolves nonnegative entries against the local sample index.
  for (std::size_t k = 0; k < neighbors.size(); ++k)
    terms[k].slot = slots.at(neighbors[k]);
}
} // namespace
void PressurePlan::Define(std::vector<WallReturn::Job>& jobs,
                          std::vector<case_io::EbBlock> const& blocks,
                          std::vector<SurfelBoxData> const& fluid,
                          amrex::BoxArray const& boxes,
                          amrex::DistributionMapping const& mapping, double h) {
  grid::CellLookup lookup(boxes);
  std::map<Cell, Patch> geometry;
  std::map<Cell, int> groups;
  int owned = 0;
  for (auto& job : jobs) {
    auto const [it, added] = groups.try_emplace(job.patch, int(groups.size()));
    job.patch_slot = it->second;
    if (added) {
      owned += int(lookup.Owner(job.patch, mapping) == pd::MyProc());
      Neighborhood(job.patch, [&](Cell const& q) { geometry.try_emplace(q); });
    }
  }
  std::vector<Cell> asked;
  auto to = GatherGeometry(geometry, asked, blocks, fluid, lookup, mapping);
  FaceMasks masks;
  for (auto const& [cell, g] : geometry)
    masks.emplace(cell, g.mask);
  double error = 0.;
  pending_faces.resize(groups.size());
  for (auto const& [cell, slot] : groups) {
    auto& face = pending_faces[slot];
    face.job = -1;
    face.begin = int(neighbors.size());
    error = std::max(
        error, Stencil(cell, geometry, masks, h, neighbors, pending_terms));
    AMREX_ALWAYS_ASSERT(neighbors.size() <=
                        std::size_t(std::numeric_limits<int>::max()));
    face.end = int(neighbors.size());
  }
  // Density requests are a subset of the geometry halo. Empty peers and
  // ranks with only exports still participate in the separate exchange.
  SelectDensities(asked, to, neighbors, pending_terms);
  auto const from = ReceiveOffsets(to, "PGE density halo overflow.");
  pending_send = ExchangePayload(asked, to, from);
  exchange.Define(from, to, staging);
  pd::ReduceRealMax(error);
  AMREX_ALWAYS_ASSERT_WITH_MESSAGE(error < 1.e-11,
                                   "Invalid affine PGE gradient.");
  amrex::Long counts[] = {owned, amrex::Long(asked.size()),
                          amrex::Long(groups.size())};
  pd::ReduceLongSum(counts, 3);
  amrex::Print() << "PGE_PLAN patches=" << counts[0] << " remote=" << counts[1]
                 << " evaluations=" << counts[2] << " stencil_error=" << error
                 << '\n';
}
void PressurePlan::Bind(ReflectedSampleIndex const& samples,
                        std::vector<WallReturn::Job> const& jobs) {
  auto slot = [&](Cell const& cell) {
    int const value = samples.Find(cell);
    AMREX_ALWAYS_ASSERT(value >= 0);
    return value;
  };
  std::vector<int> exports;
  for (auto const& cell : pending_send)
    exports.push_back(slot(cell));
  pack.Upload(exports);
  for (std::size_t k = 0; k < neighbors.size(); ++k)
    if (pending_terms[k].slot >= 0)
      pending_terms[k].slot = slot(neighbors[k]);
  for (int i = 0; i < int(jobs.size()); ++i) {
    auto& f = pending_faces.at(jobs[i].patch_slot);
    if (f.job == -1)
      f.job = i;
  }
  faces.Upload(pending_faces);
  lbm3d::detail::CopyToDevice(pending_terms, terms);
  stress.resize(pending_faces.size(), amrex::GrowthStrategy::Exact);
  std::vector<Face>().swap(pending_faces);
  std::vector<WallGradient>().swap(pending_terms);
  std::vector<Cell>().swap(neighbors);
  std::vector<Cell>().swap(pending_send);
}
PressureStress const* PressurePlan::Evaluate(
    WallReturn::Job const* jobs, PostCollisionCellValues const* samples,
    double const* velocities, double nu, EbWallParameters parameters) {
  if (auto* stats = profile::current) {
    ++stats->wall_pressure_calls;
    stats->wall_pressure_send_bytes += pack.size() * sizeof(double);
    stats->wall_pressure_recv_bytes += staging.receive.size() * sizeof(double);
  }
  {
    profile::HostTimer const timer(&profile::Metrics::wall_pressure_mpi_s);
    exchange.Begin(staging.receive.data());
  }
  ReflectedExchange::Pack(pack, staging, [=] AMREX_GPU_DEVICE(int i) noexcept {
    return PatchDensity(samples[i]);
  });
  {
    profile::HostTimer const timer(&profile::Metrics::wall_pressure_mpi_s);
    exchange.Finish(staging.send.data());
  }
  if (!staging.receive.empty())
    amrex::Gpu::copyAsync(amrex::Gpu::hostToDevice, staging.receive.begin(),
                          staging.receive.end(), staging.device.begin());
  auto const* halo = staging.device.data();
  auto const* gradient = terms.data();
  auto* out = stress.data();
  // The pressure solve has few faces per rank and long, independent roots.
  // Spread them over more blocks without splitting any face's stencil.
  auto const* face = faces.data();
  if (!faces.empty())
    amrex::ParallelFor<64>(
        static_cast<int>(faces.size()), [=] AMREX_GPU_DEVICE(int i) noexcept {
          auto const& f = face[i];
          auto const& j = jobs[f.job];
          out[i] = EvaluatePge(j, velocities + 3 * j.donor, samples, halo, nu,
                               parameters, gradient, f.begin, f.end);
        });
  return out;
}
void PressurePlan::AddStorage(ReflectedStorage& bytes) const {
  bytes.Count(bytes.device, faces, pack, terms, stress);
  bytes.Staging(staging);
  exchange.AddStorage(bytes);
}
} // namespace lbm3d::ibm::detail
