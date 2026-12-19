#ifndef LBM3D_RELAXATION_POLICY_H_
#define LBM3D_RELAXATION_POLICY_H_

#include <PhysicsParameters.H>
#include "Collision.H"
#include "Smagorinsky.H"

namespace lbm3d {

// Execution policy only. Explicit Cs=0 still has its own checkpoint identity.
inline bool
UsesMolecularRelaxation(RelaxationParameters const& parameters) noexcept {
  return parameters.cs == 0.0;
}

// Dispatch on the host, outside GPU cell loops, for both AA and IBM.
template <typename Launch>
void DispatchRelaxation(amrex::Real tau, RelaxationParameters const& parameters,
                        Launch&& launch) {
  if (UsesMolecularRelaxation(parameters)) {
    launch(MolecularRelaxation{tau});
  } else {
    auto const cs = parameters.Coefficient();
    launch(SmagorinskyRelaxation{tau, cs * cs});
  }
}

} // namespace lbm3d

#endif
