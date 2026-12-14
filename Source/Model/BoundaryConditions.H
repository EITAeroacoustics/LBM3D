#ifndef LBM3D_BOUNDARY_CONDITIONS_H_
#define LBM3D_BOUNDARY_CONDITIONS_H_

#include <AMReX_GpuQualifiers.H>
#include <AMReX_REAL.H>

#include <array>
#include <cmath>

namespace lbm3d {

// Face order is x_min, x_max, y_min, y_max, z_min, z_max.
enum class BoundaryCondition : int {
  Periodic = 0,
  NoSlipWall = 1,
  VelocityInlet = 2,
  DensityOutlet = 3,
  FarField = 4,
  Symmetry = 5,
  SlipWall = 6
};

struct FaceState {
  std::array<amrex::Real, 3> velocity{};
  amrex::Real density = 1.0;
};

struct BoundaryConditions {
  std::array<BoundaryCondition, 3> lo{BoundaryCondition::Periodic,
                                      BoundaryCondition::Periodic,
                                      BoundaryCondition::Periodic};
  std::array<BoundaryCondition, 3> hi{BoundaryCondition::Periodic,
                                      BoundaryCondition::Periodic,
                                      BoundaryCondition::Periodic};
  // Shared boundaries use one reference state until validation is complete.
  std::array<amrex::Real, 3> reference_velocity{0.0, 0.0, 0.0};
  amrex::Real reference_density = 1.0;
  bool per_face = false;
  std::array<FaceState, 6> states{};
  BoundaryCondition Face(int id) const {
    return id % 2 ? hi[id / 2] : lo[id / 2];
  }
  // Expand the shared reference only after its more restrictive layout
  // checks. All numerical boundary operators then see six explicit states.
  void ResolveFaces() {
    if (!per_face) {
      states.fill(FaceState{reference_velocity, reference_density});
      per_face = true;
    }
  }
  FaceState State(int id) const {
    return per_face ? states[id]
                    : FaceState{reference_velocity, reference_density};
  }
};

AMREX_GPU_HOST_DEVICE inline bool IsSpecular(BoundaryCondition condition) {
  return condition == BoundaryCondition::Symmetry ||
         condition == BoundaryCondition::SlipWall;
}

AMREX_GPU_HOST_DEVICE inline bool IsExtrapolated(BoundaryCondition condition) {
  return condition == BoundaryCondition::VelocityInlet ||
         condition == BoundaryCondition::DensityOutlet;
}

AMREX_GPU_HOST_DEVICE inline bool
IsReflectingBoundary(BoundaryCondition condition) {
  return condition == BoundaryCondition::NoSlipWall || IsSpecular(condition);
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
  if (boundary.per_face) {
    int extrapolated_axes = 0;
    for (int axis = 0; axis < 3; ++axis) {
      auto const lower = boundary.lo[axis], upper = boundary.hi[axis];
      if ((lower == BoundaryCondition::Periodic) !=
          (upper == BoundaryCondition::Periodic))
        return false;
      if (IsExtrapolated(lower) || IsExtrapolated(upper)) {
        if (++extrapolated_axes > 1 || !IsOpenBoundary(lower) ||
            !IsOpenBoundary(upper) || lower == upper)
          return false;
      }
    }
    return true;
  }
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

// Only the zero vector describes a quiescent inlet. A moving inlet must
// point into the domain. Tangential signs are independent of the face.
inline int InvalidInletFace(BoundaryConditions const& boundary) {
  for (int face = 0; face < 6; ++face) {
    if (boundary.Face(face) != BoundaryCondition::VelocityInlet)
      continue;
    auto const velocity = boundary.State(face).velocity;
    auto const normal = velocity[face / 2];
    if (velocity != std::array<amrex::Real, 3>{} &&
        !(face % 2 ? normal < 0 : normal > 0))
      return face;
  }
  return -1;
}

inline bool OpenBoundaryValuesValid(BoundaryConditions const& boundary) {
  if (InvalidInletFace(boundary) >= 0)
    return false;
  if (boundary.per_face) {
    for (auto const& state : boundary.states)
      if (!PrescribedVelocityValid(state.velocity) ||
          !std::isfinite(state.density) || state.density <= 0)
        return false;
    return true;
  }
  return PrescribedVelocityValid(boundary.reference_velocity) &&
         std::isfinite(boundary.reference_density) &&
         boundary.reference_density > 0.0;
}

} // namespace lbm3d

#endif
