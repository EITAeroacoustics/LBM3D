#ifndef LBM3D_PREPROCESS_REFLECTED_TRANSPORT_WRITER_H_
#define LBM3D_PREPROCESS_REFLECTED_TRANSPORT_WRITER_H_

#include "SurfelTypes.H"
#include "SurfelTolerances.H"

#include <string>
#include <vector>

namespace amrex {
class BoxArray;
class DistributionMapping;
class Geometry;
} // namespace amrex

namespace lbm3d::preprocess {

// Every rank constructs only its Surfel-owned fragments. Local source/q
// fragments stay on this rank; remote fragments cross MPI to source-box owners.
// Owners merge them and write one rank-independent file per finest-level box.
// The function checks affected target rows across ranks before returning.
void WriteConvexReflectedTransportBoxes(
    std::string const& directory, int level,
    amrex::BoxArray const& finest_boxes,
    amrex::DistributionMapping const& finest_mapping,
    amrex::Geometry const& geometry, amrex::Geometry const& coarse_geometry,
    int inlet_sponge_width_cells, int outlet_sponge_width_cells,
    std::vector<SurfaceTriangle> const& triangles, unsigned geometry_workers,
    SurfelTolerances const& tolerances = {});

} // namespace lbm3d::preprocess

#endif
