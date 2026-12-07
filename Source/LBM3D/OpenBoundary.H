#ifndef LBM3D_OPEN_BOUNDARY_H_
#define LBM3D_OPEN_BOUNDARY_H_

#include <AMReX_Box.H>
#include <AMReX_GpuContainers.H>

#include <PhysicalConditions.H>
#include <D3Q19.H>
#include <Distribution.H>

#include <vector>

namespace lbm3d {

class PhysicalPopulationReader;

// On-site D3Q19 x-low characteristic inlet anchored to a far-field velocity
// and x-high fixed-density outlet. Both faces prescribe the far-field
// transverse velocity; the transverse domain faces are periodic.
class OpenBoundary {
public:
  struct Sponge {
    int lo_x = 0;
    int hi_x = 0;
    int inlet_width = 0;
    int outlet_width = 0;
    amrex::Real maximum_strength = 0.0;
    amrex::Real reference_density = 1.0;
    amrex::GpuArray<amrex::Real, 3> reference_velocity{};
  };

  OpenBoundary(DistributionFab& distribution, amrex::Box const& domain,
               BoundaryConditions const& boundary);
  // old_step_even is the parity of the step index before the advance.
  void Apply(bool old_step_even, PhysicalPopulationReader new_physical);
  Sponge const& SpongeProfile() const { return m_sponge; }

private:
  DistributionFab& m_distribution;
  std::vector<amrex::Box> m_lo_faces;
  std::vector<amrex::Box> m_hi_faces;
  bool m_has_local_face = false;
  amrex::GpuArray<amrex::Real, 3> m_inlet_velocity{};
  amrex::Real m_outlet_density;
  Sponge m_sponge;
  amrex::GpuArray<amrex::Real, d3q19::ndir> m_weights{};
  amrex::GpuArray<int, d3q19::ndir> m_cx{};
  amrex::GpuArray<int, d3q19::ndir> m_cy{};
  amrex::GpuArray<int, d3q19::ndir> m_cz{};
  amrex::GpuArray<int, d3q19::ndir> m_opposite{};
};

} // namespace lbm3d

#endif
