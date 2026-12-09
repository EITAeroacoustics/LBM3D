#ifndef LBM3D_CASE_DEFINITION_H_
#define LBM3D_CASE_DEFINITION_H_

#include <PhysicalConditions.H>

#include <functional>
#include <memory>

namespace amrex {
class MultiFab;
}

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
  // Static finite nonnegative FP64 coefficients on affected cells of this
  // solver level; absent elsewhere. Supply the field on every MPI rank,
  // including ranks with no local sponge cells. Use a device-accessible
  // Arena. The solver retains this shared field; callers must not change its
  // coefficients while the solver exists. The reference state comes from
  // boundary.
  std::shared_ptr<amrex::MultiFab const> sponge_strength;
};

} // namespace lbm3d

#endif
