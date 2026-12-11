#ifndef LBM3D_BOUNDARY_CONDITIONS_H_
#define LBM3D_BOUNDARY_CONDITIONS_H_

#include <AMReX_GpuQualifiers.H>
#include <AMReX_REAL.H>

#include <array>
#include <cmath>

namespace lbm3d {

// Periodicity is paired across an axis. Reflecting faces use stationary
// half-way bounce-back or specular symmetry; x may use a velocity inlet and a
// fixed-density outlet. FarField is a paired open transverse condition.
enum class BoundaryCondition : int {
  Periodic = 0,
  NoSlipWall = 1,
  VelocityInlet = 2,
  DensityOutlet = 3,
  FarField = 4,
  Symmetry = 5
};

struct BoundaryConditions {
  std::array<BoundaryCondition, 3> lo{BoundaryCondition::Periodic,
                                      BoundaryCondition::Periodic,
                                      BoundaryCondition::Periodic};
  std::array<BoundaryCondition, 3> hi{BoundaryCondition::Periodic,
                                      BoundaryCondition::Periodic,
                                      BoundaryCondition::Periodic};
  // One prescribed state serves the x inlet/outlet and any y/z far-field
  // faces; separate face reference states are not represented by this model.
  std::array<amrex::Real, 3> reference_velocity{0.0, 0.0, 0.0};
  amrex::Real reference_density = 1.0;
};

AMREX_GPU_HOST_DEVICE inline bool
IsReflectingBoundary(BoundaryCondition condition) {
  return condition == BoundaryCondition::NoSlipWall ||
         condition == BoundaryCondition::Symmetry;
}

AMREX_GPU_HOST_DEVICE inline bool IsOpenBoundary(BoundaryCondition condition) {
  return condition == BoundaryCondition::VelocityInlet ||
         condition == BoundaryCondition::DensityOutlet ||
         condition == BoundaryCondition::FarField;
}

inline bool HasOpenBoundary(BoundaryConditions const& boundary) {
  for (int axis = 0; axis < 3; ++axis) {
    if (IsOpenBoundary(boundary.lo[axis]) ||
        IsOpenBoundary(boundary.hi[axis])) {
      return true;
    }
  }
  return false;
}

// Supported face pairs and their intersections are a solver contract shared
// by direct construction and case-package I/O. Geometry periodicity is checked
// by the caller because this value type does not own a Geometry.
inline bool BoundaryConfigurationValid(BoundaryConditions const& boundary) {
  auto const paired_reflecting_or_periodic = [](BoundaryCondition lower,
                                                BoundaryCondition upper) {
    return lower == upper && (lower == BoundaryCondition::Periodic ||
                              lower == BoundaryCondition::NoSlipWall ||
                              lower == BoundaryCondition::Symmetry);
  };
  bool const open_x = boundary.lo[0] == BoundaryCondition::VelocityInlet &&
                      boundary.hi[0] == BoundaryCondition::DensityOutlet;
  if (!open_x &&
      !paired_reflecting_or_periodic(boundary.lo[0], boundary.hi[0])) {
    return false;
  }
  for (int axis = 1; axis < 3; ++axis) {
    BoundaryCondition const lower = boundary.lo[axis];
    BoundaryCondition const upper = boundary.hi[axis];
    if (lower == BoundaryCondition::FarField &&
        upper == BoundaryCondition::FarField) {
      continue;
    }
    if (!paired_reflecting_or_periodic(lower, upper) ||
        (open_x && lower == BoundaryCondition::NoSlipWall)) {
      return false;
    }
  }
  return true;
}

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
  return PrescribedVelocityValid(boundary.reference_velocity) &&
         std::isfinite(boundary.reference_density) &&
         boundary.reference_density > 0.0;
}

} // namespace lbm3d

#endif
