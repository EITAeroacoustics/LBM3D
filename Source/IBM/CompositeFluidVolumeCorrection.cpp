#include "CompositeFluidVolumeCorrection.H"

#include "SurfelGpuSampler.H"
#include <BlockCellLookup.H>
#include <GridQuery.H>
#include <MassReduction.H>
#include <PhysicalPopulations.H>

#include <AMReX.H>
#include <AMReX_ParallelDescriptor.H>

#include <algorithm>
#include <cmath>
#include <limits>
#include <string>

namespace lbm3d::ibm {

namespace {
constexpr double max_fluid_volume_excess_fraction = 1.0e-12;
} // namespace

CompositeFluidVolumeCorrection::CompositeFluidVolumeCorrection(
    std::vector<std::vector<SurfelBoxData>> local_boxes_by_level,
    std::vector<DistributionFab const*> distributions,
    std::vector<amrex::Real> cell_volumes) {
  AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
      !local_boxes_by_level.empty() &&
          local_boxes_by_level.size() == distributions.size() &&
          local_boxes_by_level.size() == cell_volumes.size(),
      "Composite fluid-volume correction needs matching level data.");
  m_levels.reserve(distributions.size());
  for (std::size_t level = 0; level < distributions.size(); ++level) {
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
        distributions[level] != nullptr && std::isfinite(cell_volumes[level]) &&
            cell_volumes[level] > 0.0,
        "Composite fluid-volume correction has invalid level geometry.");
    auto const& field = *distributions[level];
    auto const layout_error =
        grid::CellLayoutError(field.boxArray(), field.DistributionMap());
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
        layout_error.empty(), "Composite fluid-volume correction level " +
                                  std::to_string(level) + ": " + layout_error);
    auto const& records = local_boxes_by_level[level];
    std::size_t count = 0;
    for (auto const& box : records)
      count += box.fluid_cells.size();
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
        count <= std::size_t(std::numeric_limits<int>::max()),
        "Too many Surfel diagnostic cells for 32-bit GPU request indices.");

    std::vector<LocalSurfelCell> cells;
    cells.reserve(count);
    auto const& boxes = field.boxArray();
    auto const& mapping = field.DistributionMap();
    int const rank = amrex::ParallelDescriptor::MyProc();
    grid::BlockCellLookup lookup(boxes);
    // SDK inputs may group cells independently of this partition. The hint
    // never determines ownership. Cache the local FAB by the actual owner.
    int previous = -1, local = -1;
    for (auto const& box : records) {
      lookup.Bind(box.box_id);
      for (auto const& fluid : box.fluid_cells) {
        AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
            std::isfinite(fluid.volume) && fluid.volume >= 0.0 &&
                fluid.volume <= cell_volumes[level] *
                                    (1.0 + max_fluid_volume_excess_fraction),
            "Refined fluid-cell volume is outside the level cell volume.");
        int const owner = lookup.Find(fluid.cell);
        if (local < 0 || previous != owner) {
          AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
              owner >= 0 && mapping[owner] == rank,
              "Surfel sample cell=(" + std::to_string(fluid.cell[0]) + "," +
                  std::to_string(fluid.cell[1]) + "," +
                  std::to_string(fluid.cell[2]) +
                  ") must belong to one valid box on rank " +
                  std::to_string(rank) +
                  "; check the fluid-cell records and current grid mapping.");
          previous = owner;
          local = field.localindex(owner);
        }
        double const missing =
            std::max(0.0, cell_volumes[level] - fluid.volume);
        cells.push_back({fluid.cell, local, missing});
        m_missing_volume += missing;
      }
    }
    // One sparse job per cell owns its weight in both diagnostics.
    std::vector<SurfelBoxData>().swap(local_boxes_by_level[level]);
    m_levels.push_back(std::make_unique<SurfelGpuSampler>(field, cells));
  }
  lbm3d::detail::SumCaseIntegral(m_missing_volume);
}

CompositeFluidVolumeCorrection::~CompositeFluidVolumeCorrection() = default;

std::size_t CompositeFluidVolumeCorrection::CellPlanBytes(bool retained) const {
  std::size_t bytes = 0;
  for (auto const& level : m_levels)
    bytes = ArrayCapacity::Sum(bytes, level->CellPlanBytes(retained));
  return bytes;
}

double CompositeFluidVolumeCorrection::MissingFluidMass(
    std::vector<PhysicalPopulationReader> const& readers) {
  AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
      readers.size() == m_levels.size(),
      "Composite fluid-volume density readers must match the levels.");
  double mass = 0.0;
  for (std::size_t level = 0; level < m_levels.size(); ++level) {
    mass += m_levels[level]->WeightedDensity(readers[level]);
  }
  lbm3d::detail::SumCaseIntegral(mass);
  return mass;
}

std::array<double, 3> CompositeFluidVolumeCorrection::MissingFluidMomentum(
    std::vector<PhysicalPopulationReader> const& readers) {
  AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
      readers.size() == m_levels.size(),
      "Composite fluid-volume momentum readers must match the levels.");
  std::array<double, 3> momentum{};
  for (std::size_t level = 0; level < m_levels.size(); ++level) {
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
        !readers[level].HasBodyForce(),
        "Composite missing-fluid lattice momentum requires zero body force.");
    // Keep the original level, cell and component accumulation order.
    for (auto const& sample :
         m_levels[level]->SampleMassVelocity(readers[level]))
      for (int axis = 0; axis < 3; ++axis)
        momentum[axis] += sample.mass * sample.velocity[axis];
  }
  lbm3d::detail::SumCaseIntegral(momentum);
  return momentum;
}

} // namespace lbm3d::ibm
