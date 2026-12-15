#ifndef LBM3D_POPULATION_STEP_CORRECTION_H_
#define LBM3D_POPULATION_STEP_CORRECTION_H_

#include "Distribution.H"

namespace lbm3d {

class PhysicalPopulationReader;

// Advanced physics-module interface, not a case-initialization interface.
// Implementations must understand AA slot ownership and be validated for both
// parities and MPI layouts. Ordinary cases use CaseDefinition instead.
// Optional correction during an AA step. The solver supplies its old-step
// parity to Prepare; corrections do not infer it locally. Prepare reads only
// the old physical state and must finish GPU reads before returning because
// collision overwrites the same storage. Apply replaces affected output slots
// once and must finish GPU writes before returning: even-step halo packing or
// the next odd-step read can follow immediately. Apply runs before forward
// halo fill on even steps and after reverse halo scatter on odd steps.
// Corrections that reconstruct postcollision populations through the reader
// must declare a sponge-free level: the reader has no Type II source
// coefficients. LBM3D checks this before each step.
class PopulationStepCorrection {
public:
  virtual ~PopulationStepCorrection() = default;

  virtual bool RequiresSpongeFreeLevel() const = 0;
  // Opt in only if odd collision may run on independent streams after
  // Prepare. Finish joins all streams and completes reverse scatter before
  // Apply. The choice must not depend on the number of local targets.
  virtual bool AllowsOddCollisionSplit() const { return false; }
  virtual void Prepare(DistributionFab const& old_state,
                       PhysicalPopulationReader const& physical,
                       amrex::Real tau, bool old_step_even) = 0;
  virtual void Apply(DistributionFab& next_state, bool old_step_even) = 0;
};

} // namespace lbm3d

#endif
