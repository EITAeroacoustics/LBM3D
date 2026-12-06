#ifndef LBM3D_CASE_DATA_H_
#define LBM3D_CASE_DATA_H_

#include <AMReX_REAL.H>

#include <array>

namespace lbm3d {

// Periodicity is paired across an axis. Walls use stationary half-way
// bounce-back; the supported open pair is x-low characteristic inlet and
// x-high fixed-density outlet. Values are stored in case package Headers.
enum class BoundaryCondition : int {
  Periodic = 0,
  NoSlipWall = 1,
  VelocityInlet = 2,
  PressureOutlet = 3
};

struct BoundaryConditions {
  std::array<BoundaryCondition, 3> lo{BoundaryCondition::Periodic,
                                      BoundaryCondition::Periodic,
                                      BoundaryCondition::Periodic};
  std::array<BoundaryCondition, 3> hi{BoundaryCondition::Periodic,
                                      BoundaryCondition::Periodic,
                                      BoundaryCondition::Periodic};
  std::array<amrex::Real, 3> inlet_velocity{0.0, 0.0, 0.0};
  amrex::Real outlet_density = 1.0;
  int inlet_sponge_width_cells = 0;
  int outlet_sponge_width_cells = 0;
};

struct BodyForce {
  amrex::Real x = 0.0;
  amrex::Real y = 0.0;
  amrex::Real z = 0.0;
};

struct MacroscopicState {
  amrex::Real rho;
  amrex::Real ux;
  amrex::Real uy;
  amrex::Real uz;
};

} // namespace lbm3d

#endif
