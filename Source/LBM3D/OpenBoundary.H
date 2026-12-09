#ifndef LBM3D_OPEN_BOUNDARY_H_
#define LBM3D_OPEN_BOUNDARY_H_

#include <AMReX_Box.H>
#include <AMReX_GpuContainers.H>

#include <array>
#include <PhysicalConditions.H>
#include <D3Q19.H>
#include <Distribution.H>

#include <vector>

namespace lbm3d {

class PhysicalPopulationReader;

// On-site D3Q19 x inlet/equilibrium outlet and optional y/z far field.
// Side faces reconstruct only incoming populations. The edge pass owns
// incoming populations at intersecting open faces.
class OpenBoundary {
public:
  OpenBoundary(DistributionFab& distribution, amrex::Box const& domain,
               BoundaryConditions const& boundary);
  // old_step_even is the parity of the step index before the advance.
  void Apply(bool old_step_even, PhysicalPopulationReader new_physical);

private:
  DistributionFab& m_distribution;
  std::vector<std::array<amrex::Box, 6>> m_face_interiors;
  std::vector<std::vector<amrex::Box>> m_intersections;
  bool m_has_local_face = false;
  amrex::GpuArray<int, 3> m_domain_lo{};
  amrex::GpuArray<int, 3> m_domain_hi{};
  amrex::GpuArray<int, 6> m_open_faces{};
  amrex::Real m_outlet_density;
  amrex::GpuArray<amrex::Real, 3> m_inlet_velocity{};
  amrex::GpuArray<amrex::Real, d3q19::ndir> m_weights{};
  amrex::GpuArray<int, d3q19::ndir> m_cx{};
  amrex::GpuArray<int, d3q19::ndir> m_cy{};
  amrex::GpuArray<int, d3q19::ndir> m_cz{};
  amrex::GpuArray<int, d3q19::ndir> m_opposite{};
};

} // namespace lbm3d

#endif
