#ifndef LBM3D_CASE_DEFINITION_H_
#define LBM3D_CASE_DEFINITION_H_

#include "BodyForce.H"
#include "BoundaryConditions.H"

#include <functional>

namespace lbm3d {

class InitialStateWriter;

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
