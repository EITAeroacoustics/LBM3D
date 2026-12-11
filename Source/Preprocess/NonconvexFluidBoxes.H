#ifndef LBM3D_PREPROCESS_NONCONVEX_FLUID_BOXES_H_
#define LBM3D_PREPROCESS_NONCONVEX_FLUID_BOXES_H_

#include "SurfaceRouting.H"

#include <SurfelData.H>

#include <vector>

namespace amrex {
class BoxArray;
class DistributionMapping;
class Geometry;
} // namespace amrex

namespace lbm3d::preprocess {

class DistributedSolidPointLocation;

// Generate only non-full-fluid cell records. All ranks call this collective
// routine for the same level; local voxels are processed in bounded batches.
std::vector<SurfelBoxData> BuildNonconvexFluidBoxData(
    amrex::BoxArray const& grid_boxes,
    amrex::DistributionMapping const& mapping, amrex::Geometry const& geometry,
    RoutedSurface const& surface,
    DistributedSolidPointLocation const& point_location,
    amrex::BoxArray const* covered_by_child, unsigned geometry_workers,
    SurfelTolerances const& tolerances = {});

} // namespace lbm3d::preprocess

#endif
