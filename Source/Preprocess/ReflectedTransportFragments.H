#ifndef LBM3D_PREPROCESS_REFLECTED_TRANSPORT_FRAGMENTS_H_
#define LBM3D_PREPROCESS_REFLECTED_TRANSPORT_FRAGMENTS_H_

#include "ReflectedTargetPlan.H"
#include "ReflectedMoments.H"
#include "SurfelPlan.H"

#include <ReflectedTransportPackage.H>

namespace lbm3d::preprocess {

// Produce one transient fragment per directional Surfel support. A source/q
// may span multiple producer boxes, so direct flow is deliberately absent.
// The destination source-box owner merges fragments before writing V13 data.
std::vector<case_io::TransportSourceFragment> BuildReflectedTransportFragments(
    int producer_box_id, std::vector<SurfelRecord> const& surfels,
    std::vector<DirectionalSurfel> const& directions,
    Point3 const& domain_lower, Point3 const& cell_size,
    FluidCellMoment const& fluid_moment, ValidGridCell const& valid_cell,
    std::uint64_t* roundoff_supports = nullptr,
    SurfelTolerances const& tolerances = {});

std::vector<ReflectedMomentJob>
BuildReflectedMomentJobs(std::vector<SurfelRecord> const& surfels,
                         std::vector<DirectionalSurfel> const& directions,
                         Point3 const& domain_lower, Point3 const& cell_size);

std::vector<case_io::TransportSourceFragment>
BuildReflectedTransportFragmentsFromMoments(
    int producer_box_id, std::vector<SurfelRecord> const& surfels,
    std::vector<DirectionalSurfel> const& directions,
    Point3 const& domain_lower, Point3 const& cell_size,
    FluidCellMoment const& fluid_moment, ValidGridCell const& valid_cell,
    std::vector<ReflectedMomentResult> const& moment_results,
    std::uint64_t* roundoff_supports = nullptr,
    std::uint64_t* swept_reference_fallbacks = nullptr,
    std::uint64_t* target_reference_fallbacks = nullptr,
    SurfelTolerances const& tolerances = {});

} // namespace lbm3d::preprocess

#endif
