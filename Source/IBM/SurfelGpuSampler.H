#ifndef LBM3D_IBM_SURFEL_GPU_SAMPLER_H_
#define LBM3D_IBM_SURFEL_GPU_SAMPLER_H_

#include <Distribution.H>

#include <AMReX_GpuContainers.H>

#include <array>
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

// Samples sparse fluid cells for composite mass and momentum diagnostics.
class SurfelGpuSampler {
public:
  SurfelGpuSampler(DistributionFab const& distribution,
                   std::vector<SurfelRequest> const& requests);

  // The returned samples remain valid until the next SampleMoments call.
  std::vector<SurfelSample> const&
  SampleMoments(PhysicalPopulationReader const& physical);
  void SampleDensity(PhysicalPopulationReader const& physical,
                     std::vector<double>& densities);

private:
  struct BoxBatch {
    int offset = 0;
    int count = 0;
  };

  DistributionFab const& m_distribution;
  std::vector<BoxBatch> m_batches;
  std::vector<int> m_original_positions;
  amrex::Gpu::DeviceVector<SurfelRequest> m_device_requests;
  amrex::Gpu::DeviceVector<SurfelSample> m_device_samples;
  amrex::Gpu::PinnedVector<SurfelSample> m_host_samples;
  std::vector<SurfelSample> m_samples;
  amrex::Gpu::DeviceVector<double> m_device_densities;
  amrex::Gpu::PinnedVector<double> m_host_densities;
};

} // namespace lbm3d::ibm

#endif
