#ifndef LBM3D_BODY_FORCE_H_
#define LBM3D_BODY_FORCE_H_

#include <AMReX_REAL.H>

#include <cmath>

namespace lbm3d {

struct BodyForce {
  amrex::Real x = 0.0;
  amrex::Real y = 0.0;
  amrex::Real z = 0.0;
};

inline bool BodyForceFinite(BodyForce const& force) {
  return std::isfinite(force.x) && std::isfinite(force.y) &&
         std::isfinite(force.z);
}

// For example, the default BodyForce{} is zero and needs no Guo source.
inline bool BodyForceZero(BodyForce const& force) {
  return force.x == 0.0 && force.y == 0.0 && force.z == 0.0;
}

} // namespace lbm3d

#endif
