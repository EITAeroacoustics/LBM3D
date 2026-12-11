#ifndef LBM3D_PREPROCESS_NONCONVEX_TRANSPORT_FRAGMENTS_H_
#define LBM3D_PREPROCESS_NONCONVEX_TRANSPORT_FRAGMENTS_H_

#include "FirstHitSupport.H"
#include "ReflectedTargetPlan.H"

#include <ReflectedTransportData.H>

#include <vector>

namespace lbm3d::preprocess {

// Build source-owned V13 fragments from a complete one-link neighborhood of
// clipped facets. The caller supplies the fluid pieces and moments of this
// source cell and the fluid status of reachable target cells.
std::vector<case_io::TransportSourceFragment> BuildNonconvexSourceFragments(
    int source_box_id, CellIndex const& source_cell, Point3 const& domain_lower,
    Point3 const& cell_size, VolumeMoment const& source_fluid,
    std::vector<ConvexPolyhedron> const& fluid_regions,
    std::vector<SurfelRecord> const& nearby_surfels,
    FluidCellMoment const& fluid_at, ValidGridCell const& valid_cell,
    SurfelTolerances const& tolerances = {});

} // namespace lbm3d::preprocess

#endif
