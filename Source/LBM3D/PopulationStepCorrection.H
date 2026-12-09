#ifndef LBM3D_POPULATION_STEP_CORRECTION_H_
#define LBM3D_POPULATION_STEP_CORRECTION_H_

#include "Distribution.H"

namespace lbm3d {

class PhysicalPopulationReader;

// Optional correction during an AA step. The solver supplies its old-step
// parity to Prepare; corrections do not infer it locally. Prepare reads only
// the old physical state and must finish GPU reads before returning because
// collision overwrites the same storage. Apply replaces affected output slots
// once and must finish GPU writes before returning: even-step halo packing or
// the next odd-step read can follow immediately. Apply runs before forward
// halo fill on even steps and after reverse halo scatter on odd steps.
// A correction that reconstructs postcollision values through the supplied
// reader must sample cells without a Type II sponge source: that reader does
// not receive the sparse source coefficients.
class PopulationStepCorrection {
public:
  virtual ~PopulationStepCorrection() = default;

  virtual void Prepare(DistributionFab const& old_state,
                       PhysicalPopulationReader const& physical,
                       amrex::Real tau, bool old_step_even) = 0;
  virtual void Apply(DistributionFab& next_state, bool old_step_even) = 0;
};

} // namespace lbm3d

#endif
