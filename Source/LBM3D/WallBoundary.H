#ifndef LBM3D_WALL_BOUNDARY_H_
#define LBM3D_WALL_BOUNDARY_H_

#include <AMReX_Box.H>
#include <AMReX_GpuContainers.H>

#include <PhysicalConditions.H>
#include "D3Q19.H"
#include "Distribution.H"

#include <vector>

namespace lbm3d {

// Stationary half-way bounce-back on physical faces. HaloExchange owns only
// inter-box and periodic exchange; this plan owns links crossing a wall.
class WallBoundary {
public:
  WallBoundary(DistributionFab& distribution, amrex::Box const& domain,
               BoundaryConditions const& boundary);

  // Apply after HaloExchange::Finish. A step begun at an even index copies
  // valid -> wall ghost; an odd index copies wall ghost -> valid. Stored
  // values are copied exactly.
  void Apply(bool old_step_even);

private:
  DistributionFab& m_distribution;
  std::vector<std::vector<amrex::Box>> m_wall_cells;
  amrex::GpuArray<int, 3> m_domain_lo{};
  amrex::GpuArray<int, 3> m_domain_hi{};
  amrex::GpuArray<int, 3> m_wall_lo{};
  amrex::GpuArray<int, 3> m_wall_hi{};
  amrex::GpuArray<int, d3q19::ndir> m_cx{};
  amrex::GpuArray<int, d3q19::ndir> m_cy{};
  amrex::GpuArray<int, d3q19::ndir> m_cz{};
  amrex::GpuArray<int, d3q19::ndir> m_opposite{};
};

} // namespace lbm3d

#endif
