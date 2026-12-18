#ifndef LBM3D_WALL_LAW_H_
#define LBM3D_WALL_LAW_H_

#include "Spalding.H"

namespace lbm3d {

// Only scalar closure is shared. Each sampler owns its distance, projection
// and population writeback. Bind the law at compile time, outside cell loops.
struct BoundSpalding {
  WallLawParameters parameters;
  static constexpr char const* name = "Spalding";
  AMREX_GPU_HOST_DEVICE WallShear Solve(amrex::Real speed, amrex::Real distance,
                                        amrex::Real nu,
                                        amrex::Real rho) const noexcept {
    return SpaldingLaw::Solve(speed, distance, nu, rho, parameters);
  }
};
using PlanarWallLaw = BoundSpalding;
using SurfaceWallLaw = SpaldingLaw;

} // namespace lbm3d

#endif
