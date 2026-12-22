#ifndef LBM3D_IBM_SURFEL_GPU_SAMPLER_H_
#define LBM3D_IBM_SURFEL_GPU_SAMPLER_H_

#include <Distribution.H>

#include <AMReX_GpuContainers.H>

#include <array>
#include <span>
#include <vector>

namespace lbm3d {

class PhysicalPopulationReader;

} // namespace lbm3d

namespace lbm3d::ibm {

struct SurfelSample {
  double rho;
  std::array<double, 3> velocity;
};

struct SurfelRequest {
  std::array<int, 3> source_cell;
};

struct LocalSurfelCell {
  std::array<int, 3> cell;
  int box;
};

// Samples sparse fluid cells for composite mass and momentum diagnostics.
class SurfelGpuSampler {
public:
  SurfelGpuSampler(DistributionFab const& distribution,
                   std::vector<SurfelRequest> const& requests,
                   std::span<double const> weights = {});

  // Local FP64 sum with the fixed weights supplied at construction.
  double WeightedDensity(PhysicalPopulationReader const& physical) const;

  // The returned samples remain valid until the next SampleMoments call.
  std::vector<SurfelSample> const&
  SampleMoments(PhysicalPopulationReader const& physical);
  void SampleDensity(PhysicalPopulationReader const& physical,
                     std::vector<double>& densities);

private:
  DistributionFab const& m_distribution;
  amrex::Gpu::DeviceVector<LocalSurfelCell> m_cells;
  amrex::Gpu::DeviceVector<double> m_weights;
  amrex::Gpu::DeviceVector<SurfelSample> m_device_samples;
  std::vector<SurfelSample> m_samples;
  amrex::Gpu::DeviceVector<double> m_device_densities;
};

} // namespace lbm3d::ibm

#endif
