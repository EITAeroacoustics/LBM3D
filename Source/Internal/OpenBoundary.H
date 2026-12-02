#ifndef LBM3D_OPEN_BOUNDARY_H_
#define LBM3D_OPEN_BOUNDARY_H_

#include <AMReX_Box.H>
#include <AMReX_GpuContainers.H>

#include <CaseData.H>
#include <D3Q19.H>
#include <Distribution.H>
#include <PhysicalPopulations.H>

#include <vector>

namespace lbm3d {

// On-site D3Q19 inlet velocity and outlet density on the x faces. The
// transverse faces are periodic, so no open-boundary edges need a closure.
class OpenBoundary {
public:
  OpenBoundary(DistributionFab& distribution, amrex::Box const& domain,
               BoundaryConditions const& boundary);
  void Apply(bool even, PhysicalPopulationReader new_physical);

private:
  DistributionFab& m_distribution;
  std::vector<amrex::Box> m_lo_faces;
  std::vector<amrex::Box> m_hi_faces;
  amrex::GpuArray<amrex::Real, 3> m_inlet_velocity{};
  amrex::Real m_outlet_density;
  amrex::GpuArray<amrex::Real, d3q19::ndir> m_weights{};
  amrex::GpuArray<int, d3q19::ndir> m_cx{};
  amrex::GpuArray<int, d3q19::ndir> m_cy{};
  amrex::GpuArray<int, d3q19::ndir> m_cz{};
  amrex::GpuArray<int, d3q19::ndir> m_opposite{};
};

} // namespace lbm3d

#endif
