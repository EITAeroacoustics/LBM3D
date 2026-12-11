#ifndef LBM3D_PREPROCESS_SURFACE_INTERSECTION_H_
#define LBM3D_PREPROCESS_SURFACE_INTERSECTION_H_

#include "SurfelTypes.H"

namespace lbm3d::preprocess {

// A closed mesh permits neighboring facets to meet only at their shared
// vertex or edge. Detect other contact or overlap, including coplanar folds.
bool TrianglesOverlapBeyondSharedBoundary(Triangle const& a, Triangle const& b);

} // namespace lbm3d::preprocess

#endif
