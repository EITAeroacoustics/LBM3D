#ifndef LBM3D_CHANNEL_WALL_H_
#define LBM3D_CHANNEL_WALL_H_

#include "Distribution.H"
#include <AMReX_GpuContainers.H>

namespace lbm3d {
class PhysicalPopulationReader;

// Two periodic tangents (x,z), fixed y walls. Only stresses cross ranks.
class ChannelWall {
public:
  ChannelWall(int layer, amrex::Real nu);
  void Define(DistributionFab& state, amrex::Box const& domain, amrex::Real dx);
  void Sample(DistributionFab const& state,
              PhysicalPopulationReader const& reader);
  void Apply(DistributionFab& state, bool old_step_even);

private:
  int m_layer;
  amrex::Real m_nu, m_distance{};
  int m_low{};
  amrex::Gpu::DeviceVector<int> m_source, m_target;
  amrex::MultiFab m_stress, m_received;
  bool m_remote = false;
  amrex::Gpu::DeviceVector<int> m_failure;
};
} // namespace lbm3d
#endif
