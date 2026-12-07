#ifndef LBM3D_CASE_DATA_H_
#define LBM3D_CASE_DATA_H_

#include <AMReX_REAL.H>

#include <array>
#include <cmath>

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

// The current x-open boundary accepts finite inlet speed below 0.3 lattice
// units and a positive outlet density. This is an input bound, not a claim
// that every accepted case satisfies the target Mach number.
inline bool OpenBoundaryValuesValid(BoundaryConditions const& boundary) {
  constexpr amrex::Real max_inlet_speed_squared = 0.09;
  auto const& velocity = boundary.inlet_velocity;
  return std::isfinite(velocity[0]) && std::isfinite(velocity[1]) &&
         std::isfinite(velocity[2]) &&
         velocity[0] * velocity[0] + velocity[1] * velocity[1] +
                 velocity[2] * velocity[2] <
             max_inlet_speed_squared &&
         std::isfinite(boundary.outlet_density) &&
         boundary.outlet_density > 0.0;
}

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
