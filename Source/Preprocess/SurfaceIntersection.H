#ifndef LBM3D_PREPROCESS_SURFACE_INTERSECTION_H_
#define LBM3D_PREPROCESS_SURFACE_INTERSECTION_H_

#include "SurfelTypes.H"

namespace lbm3d::preprocess {

// Return whether two triangles without shared vertices touch or overlap.
// The input triangles are the stored STL geometry; a contact between
// nonadjacent facets makes a closed surface unsuitable for volume cutting.
bool NonadjacentTrianglesIntersect(Triangle const& a, Triangle const& b);

} // namespace lbm3d::preprocess

#endif
