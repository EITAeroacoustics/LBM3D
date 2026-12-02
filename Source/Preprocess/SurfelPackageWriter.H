#ifndef LBM3D_PREPROCESS_SURFEL_PACKAGE_WRITER_H_
#define LBM3D_PREPROCESS_SURFEL_PACKAGE_WRITER_H_

#include "SurfelGeneration.H"

#include <SurfelPackage.H>

#include <AMReX_Geometry.H>
#include <AMReX_MultiFab.H>

namespace lbm3d::preprocess {

std::vector<SurfelBoxData>
BuildConvexSurfelBoxData(amrex::MultiFab const& macro_field,
                         amrex::Geometry const& geometry,
                         std::vector<SurfaceTriangle> const& triangles);

} // namespace lbm3d::preprocess

#endif
