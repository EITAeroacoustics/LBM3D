#ifndef LBM3D_IBM_SURFEL_GPU_SAMPLER_H_
#define LBM3D_IBM_SURFEL_GPU_SAMPLER_H_

#include "SurfelGather.H"

#include <Distribution.H>

#include <AMReX_GpuContainers.H>

#include <vector>

namespace lbm3d {

class PhysicalPopulationReader;

} // namespace lbm3d

namespace lbm3d::ibm {

// Holds source ownership and device request buffers for one fixed gather plan.
// Sample is called after a completed AA step, before the next advance.
class SurfelGpuSampler {
public:
  SurfelGpuSampler(DistributionFab const& distribution,
                   std::vector<SurfelRequest> const& requests);

  void Sample(PhysicalPopulationReader const& physical, amrex::Real tau,
              std::vector<SurfelSample>& values);
  void SampleMoments(PhysicalPopulationReader const& physical,
                     std::vector<SurfelSample>& values);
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
  amrex::Gpu::DeviceVector<double> m_device_densities;
  amrex::Gpu::PinnedVector<double> m_host_densities;
};

} // namespace lbm3d::ibm

#endif
