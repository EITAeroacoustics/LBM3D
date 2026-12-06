#ifndef LBM3D_POPULATION_STEP_CORRECTION_H_
#define LBM3D_POPULATION_STEP_CORRECTION_H_

#include "Distribution.H"

namespace lbm3d {

class PhysicalPopulationReader;

// Optional interface correction for a completed AA step. Prepare reads only
// the old physical state. Apply replaces affected output slots exactly once:
// before forward halo fill on even steps, after reverse halo scatter on odd.
class PopulationStepCorrection {
public:
  virtual ~PopulationStepCorrection() = default;

  virtual void Prepare(DistributionFab const& old_state,
                       PhysicalPopulationReader const& physical,
                       amrex::Real tau) = 0;
  virtual void Apply(DistributionFab& next_state, bool old_step_even) = 0;
};

} // namespace lbm3d

#endif
