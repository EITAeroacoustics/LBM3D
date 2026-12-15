#ifndef LBM3D_RELAXATION_POLICY_H_
#define LBM3D_RELAXATION_POLICY_H_

#include "Collision.H"
#include "Smagorinsky.H"

namespace lbm3d {

// Execution policy only. Explicit Cs=0 still has its own checkpoint identity.
inline bool UsesMolecularRelaxation(amrex::Real cs) noexcept {
  return cs == 0.0;
}

// Dispatch on the host, outside GPU cell loops, for both AA and IBM.
template <typename Launch>
void DispatchRelaxation(amrex::Real tau, amrex::Real cs, Launch&& launch) {
  if (UsesMolecularRelaxation(cs)) {
    launch(MolecularRelaxation{tau});
  } else {
    launch(SmagorinskyRelaxation{tau, cs * cs});
  }
}

} // namespace lbm3d

#endif
