#ifndef LBM3D_OPEN_BOUNDARY_H_
#define LBM3D_OPEN_BOUNDARY_H_

#include <AMReX_Box.H>
#include <AMReX_GpuContainers.H>

#include <D3Q19.H>
#include <Distribution.H>
#include <BoundaryConditions.H>

#include <array>
#include <vector>

namespace lbm3d {

class PhysicalPopulationReader;

// On-site D3Q19 velocity inlet, density outlet, and optional y/z far field.
// The x faces use non-equilibrium extrapolation from the adjacent fluid cell.
// An x-open/symmetry edge without another open face uses the x-face
// extrapolation. Other intersections fill missing open links after reflection;
// a reflected link stays with ReflectingBoundary when its source exists.
class OpenBoundary {
public:
  OpenBoundary(DistributionFab& distribution, amrex::Box const& domain,
               BoundaryConditions const& boundary);
  // Enqueue after HaloExchange::Finish; the caller synchronizes after all
  // boundary modules. old_step_even is the pre-advance step parity.
  void Apply(bool old_step_even, PhysicalPopulationReader post_step_reader);

private:
  struct LocalPlan {
    int local_box;
    std::array<amrex::Box, 6> face_interiors;
    std::vector<amrex::Box> intersections;
  };

  DistributionFab& m_distribution;
  std::vector<LocalPlan> m_local_plans;
  amrex::GpuArray<int, 3> m_domain_lo{};
  amrex::GpuArray<int, 3> m_domain_hi{};
  amrex::GpuArray<BoundaryCondition, 6> m_face_conditions{};
  amrex::Real m_reference_density;
  amrex::GpuArray<amrex::Real, 3> m_reference_velocity{};
  amrex::GpuArray<amrex::Real, d3q19::ndir> m_weights{};
  amrex::GpuArray<int, d3q19::ndir> m_cx{};
  amrex::GpuArray<int, d3q19::ndir> m_cy{};
  amrex::GpuArray<int, d3q19::ndir> m_cz{};
  amrex::GpuArray<int, d3q19::ndir> m_opposite{};
};

} // namespace lbm3d

#endif
