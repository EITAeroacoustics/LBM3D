#ifndef LBM3D_CASE_DEFINITION_H_
#define LBM3D_CASE_DEFINITION_H_

#include <PhysicalConditions.H>

#include <functional>

namespace lbm3d {

class InitialStateWriter;

// One-shot host callback supplies the initial macro state to the writer.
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
