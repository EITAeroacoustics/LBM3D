#ifndef LBM3D_POPULATION_STEP_CORRECTION_H_
#define LBM3D_POPULATION_STEP_CORRECTION_H_

#include "Distribution.H"

namespace lbm3d {

class PhysicalPopulationReader;

// Optional interface correction for a completed AA step. The solver supplies
// its old-step parity to Prepare; corrections do not infer it locally. Prepare
// reads only the old physical state. Apply replaces affected output slots once:
// before forward halo fill on even steps, after reverse halo scatter on odd.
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
