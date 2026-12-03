#ifndef LBM3D_IBM_SURFEL_GPU_BOUNCE_H_
#define LBM3D_IBM_SURFEL_GPU_BOUNCE_H_

#include "SurfelBounce.H"

#include <AMReX_GpuContainers.H>

namespace lbm3d::ibm {

class SurfelGpuBounce {
public:
  SurfelGpuBounce(std::vector<SurfelBoxData> const& boxes,
                  std::array<double, 3> const& moment_center);

  BounceResult Compute(std::vector<SurfelSample> const& samples);

  // Trivially copyable device plan record.
  struct DirectionJob {
    int first_support;
    int support_count;
    std::array<int, 3> incoming_velocity;
    std::array<int, 3> outgoing_velocity;
    double weight;
    std::array<double, 3> radius;
  };

private:
  std::vector<BounceContribution> m_contributions;
  amrex::Gpu::DeviceVector<DirectionJob> m_jobs;
  amrex::Gpu::DeviceVector<double> m_volumes;
  amrex::Gpu::DeviceVector<SurfelSample> m_samples;
  amrex::Gpu::DeviceVector<double> m_masses;
  amrex::Gpu::DeviceVector<double> m_incoming;
  amrex::Gpu::DeviceVector<double> m_outgoing;
  amrex::Gpu::DeviceVector<double> m_loads;
  amrex::Gpu::PinnedVector<double> m_host_masses;
  amrex::Gpu::PinnedVector<double> m_host_loads;
};

} // namespace lbm3d::ibm

#endif
