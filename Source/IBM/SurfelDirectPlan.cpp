#include "SurfelDirectPlan.H"
#include "SurfelGrid.H"

#include <D3Q19.H>

#include <AMReX.H>
#include <AMReX_ParallelDescriptor.H>

#include <algorithm>
#include <array>
#include <set>
#include <vector>

namespace lbm3d::ibm {
namespace {

double VolumeAt(SparseCellVolumes const& volumes,
                std::array<int, 3> const& cell, double full_volume) {
  auto const found = volumes.find(cell);
  return found == volumes.end() ? full_volume : found->second;
}

} // namespace

std::vector<DirectTransportRecord> BuildSurfelDirectPlan(
    SparseCellVolumes const& nearby_volumes, SweptVolumes const& swept_volumes,
    amrex::BoxArray const& boxes, amrex::DistributionMapping const& mapping,
    amrex::Geometry const& geometry) {
  int const my_rank = amrex::ParallelDescriptor::MyProc();
  double full_volume = 1.0;
  for (int axis = 0; axis < 3; ++axis) {
    full_volume *= geometry.CellSize(axis);
  }
  std::set<std::array<int, 3>> candidate_sources;
  for (auto const& [special_cell, volume] : nearby_volumes) {
    (void)volume;
    for (int q = 0; q < d3q19::ndir; ++q) {
      std::array<int, 3> source{};
      if (detail::ShiftCell(special_cell, q, -1, geometry, source) &&
          detail::FindOwnerOfCell(source, boxes, mapping) == my_rank) {
        candidate_sources.insert(source);
      }
    }
  }
  for (auto const& [source, volume] : swept_volumes) {
    (void)volume;
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
        detail::OwnerOfCell(source.cell, boxes, mapping) == my_rank,
        "Surfel swept source must belong to the current rank.");
    candidate_sources.insert(source.cell);
  }
  std::vector<DirectTransportRecord> records;
  for (auto const& source : candidate_sources) {
    double const source_volume = VolumeAt(nearby_volumes, source, full_volume);
    for (int q = 1; q < d3q19::ndir; ++q) {
      std::array<int, 3> target{};
      if (!detail::ShiftCell(source, q, 1, geometry, target)) {
        continue;
      }
      if (detail::FindOwnerOfCell(target, boxes, mapping) < 0) {
        continue;
      }
      double const target_volume =
          VolumeAt(nearby_volumes, target, full_volume);
      if (target_volume == 0.0) {
        continue;
      }
      auto const found = swept_volumes.find({source, q});
      double const swept_volume =
          found == swept_volumes.end() ? 0.0 : found->second;
      if (source_volume == full_volume && target_volume == full_volume &&
          swept_volume == 0.0) {
        continue;
      }
      AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
          swept_volume <= source_volume + 1.e-12 * full_volume,
          "Surfel swept volume cannot exceed its fluid source volume.");
      double const direct_volume = std::max(0.0, source_volume - swept_volume);
      records.push_back({source, target, q, source_volume, target_volume,
                         swept_volume, direct_volume});
    }
  }
  return records;
}

} // namespace lbm3d::ibm
