#ifndef LBM3D_PREPROCESS_FIRST_HIT_SUPPORT_H_
#define LBM3D_PREPROCESS_FIRST_HIT_SUPPORT_H_

#include "SurfelGeneration.H"

#include <vector>

namespace lbm3d::preprocess {

// Research-only exact-polyhedron first-hit support for one source voxel and
// one incoming facet. Nearby surfels must include every facet crossed by the
// source trajectories within one lattice step; fluid regions are the convex
// pieces of that source voxel. Build once, then partition the same pieces
// among reflected target cells.
std::vector<ConvexPolyhedron> BuildFirstHitSupportPieces(
    SurfelRecord const& candidate,
    std::vector<SurfelRecord const*> const& nearby_surfels,
    Point3 const& displacement, VoxelBox const& source_voxel,
    std::vector<ConvexPolyhedron> const& fluid_regions,
    SurfelTolerances const& tolerances = {});

VolumeMoment
FirstHitSupportMoment(SurfelRecord const& candidate,
                      std::vector<SurfelRecord const*> const& nearby_surfels,
                      Point3 const& displacement, VoxelBox const& source_voxel,
                      std::vector<ConvexPolyhedron> const& fluid_regions,
                      SurfelTolerances const& tolerances = {});

// Moments of a previously constructed first-hit support. The first moment is
// relative to source_voxel.lower, as in the V13 transport record.
SweptVolumeMoments
FirstHitSupportMoments(std::vector<ConvexPolyhedron> const& source_pieces,
                       VoxelBox const& source_voxel);

// The returned centroid is in source space, matching V13 transport moments.
VolumeMoment FirstHitReflectedTargetMoment(
    std::vector<ConvexPolyhedron> const& source_pieces,
    SurfelRecord const& candidate, Point3 const& displacement,
    VoxelBox const& source_voxel, VoxelBox const& target_voxel,
    SurfelTolerances const& tolerances = {});

SweptVolumeMoments FirstHitReflectedTargetMoments(
    std::vector<ConvexPolyhedron> const& source_pieces,
    SurfelRecord const& candidate, Point3 const& displacement,
    VoxelBox const& source_voxel, VoxelBox const& target_voxel,
    SurfelTolerances const& tolerances = {});

} // namespace lbm3d::preprocess

#endif
