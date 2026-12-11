#ifndef LBM3D_PREPROCESS_FIRST_HIT_SUPPORT_H_
#define LBM3D_PREPROCESS_FIRST_HIT_SUPPORT_H_

#include "SurfelGeneration.H"

#include <vector>

namespace lbm3d::preprocess {

// Research-only exact-polyhedron first-hit support for one source voxel and
// one incoming facet. Nearby surfels must include every facet crossed by the
// source trajectories within one lattice step; fluid regions are the convex
// pieces of that source voxel. Does not yet produce reflected target moments.
VolumeMoment
FirstHitSupportMoment(SurfelRecord const& candidate,
                      std::vector<SurfelRecord const*> const& nearby_surfels,
                      Point3 const& displacement, VoxelBox const& source_voxel,
                      std::vector<ConvexPolyhedron> const& fluid_regions,
                      SurfelTolerances const& tolerances = {});

} // namespace lbm3d::preprocess

#endif
