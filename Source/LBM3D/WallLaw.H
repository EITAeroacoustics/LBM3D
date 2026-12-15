#ifndef LBM3D_WALL_LAW_H_
#define LBM3D_WALL_LAW_H_

#include "Spalding.H"

namespace lbm3d {

// Only scalar closure is shared. Each sampler owns its distance, projection
// and population writeback. Bind the law at compile time, outside cell loops.
using PlanarWallLaw = SpaldingLaw;
using SurfaceWallLaw = SpaldingLaw;

} // namespace lbm3d

#endif
