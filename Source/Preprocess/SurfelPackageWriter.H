#ifndef LBM3D_PREPROCESS_SURFEL_PACKAGE_WRITER_H_
#define LBM3D_PREPROCESS_SURFEL_PACKAGE_WRITER_H_

#include "SurfelGeneration.H"

#include <SurfelPackage.H>

#include <AMReX_BoxArray.H>
#include <AMReX_DistributionMapping.H>
#include <AMReX_Geometry.H>

namespace lbm3d::preprocess {

std::vector<SurfelBoxData> BuildConvexSurfelBoxData(
    amrex::BoxArray const& grid_boxes,
    amrex::DistributionMapping const& mapping, amrex::Geometry const& geometry,
    std::vector<SurfaceTriangle> const& triangles, unsigned geometry_workers,
    SurfelTolerances const& tolerances = {});

std::vector<SurfelBoxData> BuildConvexFluidBoxData(
    amrex::BoxArray const& grid_boxes,
    amrex::DistributionMapping const& mapping, amrex::Geometry const& geometry,
    std::vector<SurfaceTriangle> const& triangles,
    amrex::BoxArray const& covered_by_child, unsigned geometry_workers,
    SurfelTolerances const& tolerances = {});

} // namespace lbm3d::preprocess

#endif
