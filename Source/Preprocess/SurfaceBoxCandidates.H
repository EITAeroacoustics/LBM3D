#ifndef LBM3D_PREPROCESS_SURFACE_BOX_CANDIDATES_H_
#define LBM3D_PREPROCESS_SURFACE_BOX_CANDIDATES_H_

#include "SurfelTypes.H"

#include <AMReX_BoxArray.H>
#include <AMReX_Geometry.H>

#include <cstddef>
#include <vector>

namespace lbm3d::preprocess {

// Return input-order triangle indices for each locally owned box. Routing a
// triangle once avoids scanning the complete surface for every grid box.
std::vector<std::vector<std::size_t>> BuildSurfaceBoxCandidates(
    std::vector<SurfaceTriangle> const& triangles, amrex::BoxArray const& boxes,
    amrex::Geometry const& geometry, std::vector<int> const& owned_boxes);

} // namespace lbm3d::preprocess

#endif
