#ifndef LBM3D_PHYSICAL_CONDITIONS_H_
#define LBM3D_PHYSICAL_CONDITIONS_H_

#include <AMReX_REAL.H>

#include <array>
#include <cmath>

namespace lbm3d {

// Periodicity is paired across an axis. Walls use stationary half-way
// bounce-back; x may use a characteristic inlet and fixed-density outlet.
// FarField is a paired open condition for transverse faces.
enum class BoundaryCondition : int {
  Periodic = 0,
  NoSlipWall = 1,
  VelocityInlet = 2,
  PressureOutlet = 3,
  FarField = 4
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
};

// Input bound for prescribed reference velocities in lattice units. It does
// not guarantee that the evolved flow satisfies the target Mach number.
inline bool
PrescribedVelocityValid(std::array<amrex::Real, 3> const& velocity) {
  constexpr amrex::Real max_speed_squared = 0.09;
  return std::isfinite(velocity[0]) && std::isfinite(velocity[1]) &&
         std::isfinite(velocity[2]) &&
         velocity[0] * velocity[0] + velocity[1] * velocity[1] +
                 velocity[2] * velocity[2] <
             max_speed_squared;
}

inline bool OpenBoundaryValuesValid(BoundaryConditions const& boundary) {
  return PrescribedVelocityValid(boundary.inlet_velocity) &&
         std::isfinite(boundary.outlet_density) &&
         boundary.outlet_density > 0.0;
}

struct BodyForce {
  amrex::Real x = 0.0;
  amrex::Real y = 0.0;
  amrex::Real z = 0.0;
};

} // namespace lbm3d

#endif
