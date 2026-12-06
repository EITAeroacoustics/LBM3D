#ifndef LBM3D_PREPROCESS_SURFEL_PACKAGE_WRITER_H_
#define LBM3D_PREPROCESS_SURFEL_PACKAGE_WRITER_H_

#include "SurfelTolerances.H"
#include "SurfelTypes.H"

#include <SurfelPackage.H>

#include <vector>

namespace amrex {
class BoxArray;
class DistributionMapping;
class Geometry;
} // namespace amrex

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
