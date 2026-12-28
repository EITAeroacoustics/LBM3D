#ifndef LBM3D_IBM_SURFEL_GPU_SAMPLER_H_
#define LBM3D_IBM_SURFEL_GPU_SAMPLER_H_

#include <BoundaryPlan.H>
#include <ArrayCapacity.H>
#include <Distribution.H>

#include <AMReX_GpuContainers.H>

#include <array>
#include <vector>

namespace lbm3d {

class PhysicalPopulationReader;

} // namespace lbm3d

namespace lbm3d::ibm {

struct WeightedSurfelSample {
  double mass;
  std::array<double, 3> velocity;
};

struct LocalSurfelCell {
  std::array<int, 3> cell;
  int box;
  double missing_volume;
};

// Samples sparse fluid cells for composite mass and momentum diagnostics.
class SurfelGpuSampler {
public:
  SurfelGpuSampler(DistributionFab const& distribution,
                   std::vector<LocalSurfelCell> const& cells);

  // Local FP64 sum with the fixed weights supplied at construction.
  double WeightedDensity(PhysicalPopulationReader const& physical) const;

  std::size_t CellPlanBytes(bool retained) const {
    return ArrayCapacity::Bytes(retained ? m_cells.capacity() : m_cells.size(),
                                sizeof(LocalSurfelCell));
  }

  // Return mass and velocity in cell order until the next sample call.
  std::vector<WeightedSurfelSample> const&
  SampleMassVelocity(PhysicalPopulationReader const& physical);

private:
  DistributionFab const& m_distribution;
  lbm3d::detail::BoundaryPlan<LocalSurfelCell> m_cells;
  amrex::Gpu::DeviceVector<WeightedSurfelSample> m_device_samples;
  std::vector<WeightedSurfelSample> m_samples;
};

} // namespace lbm3d::ibm

#endif
