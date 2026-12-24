#ifndef LBM3D_CHANNEL_WALL_H_
#define LBM3D_CHANNEL_WALL_H_

#include <PhysicsParameters.H>
#include "BoundaryPlan.H"
#include "Distribution.H"
#include <AMReX_Geometry.H>
#include <AMReX_GpuContainers.H>
#include <AMReX_iMultiFab.H>

namespace lbm3d {
class PhysicalPopulationReader;

// Two periodic tangents (x,z), fixed y walls. Exchange wall stresses and
// diagonal edge links.
class ChannelWall {
public:
  ChannelWall(int layer, amrex::Real nu, WallLawParameters law,
              WallReflection reflection = WallReflection::SameCell);
  void Define(DistributionFab& state, amrex::Geometry const& geometry,
              amrex::Real dx);
  void Sample(DistributionFab const& state,
              PhysicalPopulationReader const& reader);
  void Apply(DistributionFab& state, bool old_step_even);

  amrex::MultiFab const* LastStress() const {
    if (!m_sampled)
      return nullptr;
    return &m_stress;
  }

  amrex::iMultiFab const* Arrivals() const {
    return m_centered ? &m_arrival : nullptr;
  }
  int const* TargetBoxes() const { return m_target.data(); }
  std::size_t DeviceBytes() const {
    return m_source.DeviceBytes() + m_remote_source.DeviceBytes() +
           m_target.DeviceBytes() + m_failure.size() * sizeof(int) +
           LocalFabBytes(m_stress) +
           (m_remote ? LocalFabBytes(m_outgoing) : 0) +
           (m_centered ? LocalFabBytes(m_send) + LocalFabBytes(m_arrival) : 0);
  }

private:
  bool m_centered;
  bool m_sampled = false;
  WallLawParameters m_law;
  int m_layer;
  amrex::Real m_nu, m_distance{};
  int m_low{};
  detail::BoundaryPlan<int> m_source, m_remote_source, m_target;
  amrex::MultiFab m_stress, m_outgoing;
  amrex::iMultiFab m_send, m_arrival;
  amrex::Periodicity m_period;
  int m_high{};
  bool m_remote = false;
  amrex::Gpu::DeviceVector<int> m_failure;
};
} // namespace lbm3d
#endif
