#ifndef LBM3D_CASE_DEFINITION_H_
#define LBM3D_CASE_DEFINITION_H_

#include <BodyForce.H>
#include <BoundaryConditions.H>

#include <AMReX_REAL.H>

#include <array>
#include <functional>
#include <memory>
#include <optional>

namespace amrex {
class MultiFab;
}

namespace lbm3d {

class InitialStateWriter;

// One-shot host callback supplies the initial macro state to the writer.
using InitialCondition = std::function<void(InitialStateWriter&)>;

// Common equilibrium state for every cell in a sponge field. Density must be
// positive and prescribed lattice speed below 0.3. It is separate from the
// boundary conditions because the sponge is a volume source.
struct SpongeReferenceState {
  amrex::Real density;
  std::array<amrex::Real, 3> velocity;
};

// Case-specific inputs only; the solver owns equilibrium, forcing and AA.
struct CaseDefinition {
  InitialCondition initial_condition;
  BoundaryConditions boundary;
  // Uniform physical force density. Zero means an unforced case.
  BodyForce uniform_body_force;
  // Static finite nonnegative FP64 coefficients on cell-centered boxes of
  // this solver level; absent elsewhere. Supply the field on every MPI rank,
  // including ranks with no local sponge cells. Use a device-accessible
  // Arena. The solver retains this shared field; callers must not change its
  // coefficients while the solver exists. A sponge_reference is required
  // when this field is present.
  std::shared_ptr<amrex::MultiFab const> sponge_strength;
  std::optional<SpongeReferenceState> sponge_reference;
};

} // namespace lbm3d

#endif
