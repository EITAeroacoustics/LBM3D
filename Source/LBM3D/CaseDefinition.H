#ifndef LBM3D_CASE_DEFINITION_H_
#define LBM3D_CASE_DEFINITION_H_

#include "BodyForce.H"
#include "BoundaryConditions.H"

#include <functional>

namespace lbm3d {

class InitialStateWriter;

// Approximate sea-level air kinematic viscosity at 15 C, in m^2/s.
inline constexpr amrex::Real default_nu = 1.4e-5;

// Host callback chooses the case's GPU callable initial macro field.
using InitialCondition = std::function<void(InitialStateWriter&)>;

// Case-specific inputs only; the solver owns equilibrium, forcing and AA.
struct CaseDefinition {
  InitialCondition initial_condition;
  BoundaryConditions boundary;
  // Uniform physical force density. Zero means an unforced case.
  BodyForce uniform_body_force;
};

} // namespace lbm3d

#endif
