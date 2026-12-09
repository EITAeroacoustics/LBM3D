#ifndef LBM3D_CASE_DEFINITION_H_
#define LBM3D_CASE_DEFINITION_H_

#include <PhysicalConditions.H>
#include <AMReX_MultiFab.H>

#include <functional>
#include <memory>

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
  // One FP64 coefficient on each affected level-0 cell; absent elsewhere.
  // The reference density and velocity come from boundary.
  std::shared_ptr<amrex::MultiFab> sponge_strength;
};

} // namespace lbm3d

#endif
