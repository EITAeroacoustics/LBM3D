#ifndef LBM3D_IBM_SURFEL_GPU_BOUNCE_H_
#define LBM3D_IBM_SURFEL_GPU_BOUNCE_H_

#include "SurfelBounce.H"

#include <AMReX_GpuContainers.H>

#include <array>

namespace lbm3d::ibm {

struct SurfelLoadPartial {
  double force[3];
  double torque[3];
  double incoming_mass;
  double outgoing_mass;
  double maximum_residual;
};

class SurfelGpuBounce {
public:
  // Only force/torque diagnostics are skipped when collect_loads is false.
  SurfelGpuBounce(std::vector<SurfelBoxData> const& boxes,
                  std::array<double, 3> const& moment_center,
                  bool collect_loads = true);

  // The returned workspace remains valid until the next Compute call.
  BounceResult const& Compute(std::vector<SurfelSample> const& samples);
  void SetCollectLoads(bool collect_loads);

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
  bool m_load_buffers_allocated;
  bool m_collect_loads;
  BounceResult m_result;
  amrex::Gpu::DeviceVector<DirectionJob> m_jobs;
  amrex::Gpu::DeviceVector<double> m_volumes;
  amrex::Gpu::DeviceVector<SurfelSample> m_samples;
  amrex::Gpu::DeviceVector<double> m_masses;
  amrex::Gpu::DeviceVector<double> m_incoming;
  amrex::Gpu::DeviceVector<double> m_outgoing;
  amrex::Gpu::DeviceVector<SurfelLoadPartial> m_load_partials;
  amrex::Gpu::DeviceVector<double> m_loads;
  amrex::Gpu::PinnedVector<double> m_host_masses;
  amrex::Gpu::PinnedVector<double> m_host_loads;
};

} // namespace lbm3d::ibm

#endif
