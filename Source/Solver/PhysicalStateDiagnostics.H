#ifndef LBM3D_PHYSICAL_STATE_DIAGNOSTICS_H_
#define LBM3D_PHYSICAL_STATE_DIAGNOSTICS_H_

#include <AMReX_INT.H>
#include <AMReX_REAL.H>

#include <array>

namespace lbm3d {

class LBM3D;

// Collective, read-only check of completed physical populations. Location,
// direction, step, and level describe the first invalid state only. Direction
// 19 means populations are positive but the moments are invalid.
struct PhysicalStateCheck {
  amrex::Long invalid_cells = 0;
  int step = 0;
  int level = -1;
  std::array<int, 3> first_cell{};
  int first_direction = -1;
  bool first_located = false;

  bool Valid() const { return invalid_cells == 0; }
};

// Populated only for a valid sampled state at or above the low-Mach target.
// Indices refer to this level. Position is the dimensionless lattice center.
struct MachPeak {
  static constexpr amrex::Real limit = 0.3;
  int level = -1;
  int level_step = 0;
  int rank = -1;
  std::array<int, 3> cell{};
  std::array<amrex::Real, 3> position{};
};

// Valid-cell means and extrema of physical populations. A partial level uses
// its own valid cells; call collectively only when these metrics are needed.
struct PhysicalStateMetrics {
  amrex::Long valid_cells = 0;
  amrex::Real mean_rho = 0.0;
  amrex::Real mean_kinetic = 0.0;
  unsigned long long nonfinite = 0;
  amrex::Real min_rho = 0.0;
  amrex::Real min_f = 0.0;
  // Maximum physical speed divided by the D3Q19 lattice sound speed.
  amrex::Real max_ma = 0.0;
  MachPeak peak{};

  bool Valid() const { return nonfinite == 0 && min_rho > 0.0 && min_f > 0.0; }
};

// Call collectively after initialization or a completed step. This does not
// change solver state or impose a diagnostic schedule on either solver driver.
PhysicalStateCheck CheckPhysicalState(LBM3D const& solver);
PhysicalStateMetrics ReducePhysicalStateMetrics(LBM3D const& solver);

} // namespace lbm3d

#endif
