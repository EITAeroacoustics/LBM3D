#include "CompositeFluidVolumeCorrection.H"

#include "SurfelGpuSampler.H"
#include <GridQuery.H>
#include <PhysicalPopulations.H>

#include <AMReX.H>
#include <AMReX_ParallelDescriptor.H>

#include <algorithm>
#include <cmath>
#include <utility>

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
    std::vector<SurfelRequest> requests;
    Level data;
    for (auto const& box : local_boxes_by_level[level]) {
      for (auto const& fluid : box.fluid_cells) {
        AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
            std::isfinite(fluid.volume) && fluid.volume >= 0.0 &&
                fluid.volume <= cell_volumes[level] *
                                    (1.0 + max_fluid_volume_excess_fraction),
            "Refined fluid-cell volume is outside the level cell volume.");
        requests.push_back({fluid.cell});
        double const missing =
            std::max(0.0, cell_volumes[level] - fluid.volume);
        data.missing_volumes.push_back(missing);
        m_missing_volume += missing;
      }
    }
    data.sampler = std::make_unique<SurfelGpuSampler>(field, requests);
    data.densities.resize(data.missing_volumes.size());
    m_levels.push_back(std::move(data));
  }
  amrex::ParallelDescriptor::ReduceRealSum(m_missing_volume);
}

CompositeFluidVolumeCorrection::~CompositeFluidVolumeCorrection() = default;

double CompositeFluidVolumeCorrection::MissingFluidMass(
    std::vector<PhysicalPopulationReader> const& readers) {
  AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
      readers.size() == m_levels.size(),
      "Composite fluid-volume density readers must match the levels.");
  double mass = 0.0;
  for (std::size_t level = 0; level < m_levels.size(); ++level) {
    auto& data = m_levels[level];
    data.sampler->SampleDensity(readers[level], data.densities);
    for (std::size_t index = 0; index < data.densities.size(); ++index) {
      mass += data.missing_volumes[index] * data.densities[index];
    }
  }
  amrex::ParallelDescriptor::ReduceRealSum(mass);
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
    auto& data = m_levels[level];
    auto const& samples = data.sampler->SampleMoments(readers[level]);
    for (std::size_t index = 0; index < samples.size(); ++index) {
      double const mass = data.missing_volumes[index] * samples[index].rho;
      for (int axis = 0; axis < 3; ++axis) {
        momentum[axis] += mass * samples[index].velocity[axis];
      }
    }
  }
  amrex::ParallelDescriptor::ReduceRealSum(momentum.data(), 3);
  return momentum;
}

} // namespace lbm3d::ibm
