#include "CurvedWall.H"
#include "WallStressProjection.H"
#include <PhysicalPopulations.H>
#include <GridQuery.H>
#include <cmath>
#include <map>
#include <sstream>
#include <stdexcept>

namespace lbm3d::ibm::detail {

CurvedWall::CurvedWall(std::vector<case_io::EbBlock> const& blocks,
                       std::vector<SurfelBoxData> const& fluid,
                       amrex::Geometry const& geometry) {
  std::map<case_io::CellIndex, case_io::Point3> centers;
  for (auto const& box : fluid)
    for (auto const& cell : box.fluid_cells)
      if (cell.volume > 0)
        centers.emplace(cell.cell, cell.centroid);
  sites.reserve(centers.size());
  double const h = geometry.CellSize(0);
  for (auto const& box : blocks) {
    for (auto const& patch : box.boundaries) {
      auto const it = centers.find(patch.cell);
      AMREX_ALWAYS_ASSERT_WITH_MESSAGE(it != centers.end(),
                                       "EB2 wall lacks its cut fluid cell.");
      // V24 fluid centroids are global. Surface centroids are measured
      // from the lower corner, with the EB2 normal pointing into solid.
      double distance = 0;
      for (int d = 0; d < 3; ++d) {
        double const local = it->second[d] - geometry.LoEdge(patch.cell[d], d);
        distance += (patch.centroid[d] - local) * patch.normal[d];
      }
      auto const& c = patch.cell;
      AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
          distance > 0 && std::isfinite(distance),
          "Invalid wall distance at (" + std::to_string(c[0]) + "," +
              std::to_string(c[1]) + "," + std::to_string(c[2]) + ").");
      sites.push_back({c, patch.normal, distance / h, box.box_id, -1});
      centers.erase(it);
    }
  }
  AMREX_ALWAYS_ASSERT_WITH_MESSAGE(centers.empty(),
                                   "Missing EB2 patch for cut fluid cell.");
}

void CurvedWall::Bind(DistributionFab const& state,
                      ReflectedSampleIndex const& samples) {
  field = &state;
  outer->Bind(state);
  std::vector<Job>().swap(sites);
  grid::CellLookup lookup(state.boxArray());
  for (auto const& row : response->Cells()) {
    if (row.traction_only)
      continue;
    int const grid = lookup.Find(row.cell);
    AMREX_ALWAYS_ASSERT(grid >= 0);
    sites.push_back({row.cell, row.normal, 0., grid, -1});
  }
  response->Bind(samples);
  for (auto& site : sites) {
    site.grid = state.localindex(site.grid);
    site.sample = samples.Find(site.cell);
    AMREX_ALWAYS_ASSERT(site.grid >= 0 && site.sample >= 0);
  }
  if (!sites.empty()) {
    jobs.Upload(sites);
  }
  std::vector<Job>().swap(sites);
}

void CurvedWall::Collide(PhysicalPopulationReader const& reader, double,
                         PostCollisionCellValues* samples) {
  AMREX_ALWAYS_ASSERT(field && response);
  observed = outer->Gather(reader);
  if (jobs.empty())
    return;
  prepared = samples;
  bool const filter = filter_shear;
  jobs.Submit([=] AMREX_GPU_DEVICE(Job const& job, int) noexcept {
    ReconstructWallCell(samples[job.sample].populations, job.normal, filter);
  });
}

void CurvedWall::WriteRest(DistributionFab& next) {
  if (jobs.empty())
    return;
  AMREX_ALWAYS_ASSERT(prepared && field == &next);
  auto const states = next.arrays();
  auto const* values = prepared;
  jobs.Submit([=] AMREX_GPU_DEVICE(Job const& job, int) noexcept {
    constexpr double weight =
        double(d3q19::weight_numerators[0]) / d3q19::weight_denominator;
    auto const& c = job.cell;
    states[job.grid](c[0], c[1], c[2], 0) =
        EncodePopulation(values[job.sample].populations[0], weight);
  });
  // ReflectedTargetWriter joins this stream before the next halo exchange.
  prepared = nullptr;
}

void CurvedWall::AddStorage(ReflectedStorage& bytes) const {
  bytes.device += PayloadBytes(jobs);
  if (outer)
    outer->AddStorage(bytes);
  if (response)
    response->AddStorage(bytes);
}

} // namespace lbm3d::ibm::detail
