#ifndef LBM3D_PREPROCESS_REFLECTED_TRANSPORT_AUDIT_H_
#define LBM3D_PREPROCESS_REFLECTED_TRANSPORT_AUDIT_H_

#include "ReflectedTargetPlan.H"

#include <ReflectedTransportPackage.H>

#include <AMReX_BoxArray.H>
#include <AMReX_DistributionMapping.H>

#include <vector>

namespace lbm3d::preprocess {

// Check volume row closure for every affected physical target/direction,
// including the ordinary predecessor when it has no reflected source plan.
// Explicit target contributions and predecessor queries cross MPI directly
// between current box owners; no rank holds the full transport plan.
void ValidateReflectedTransportRows(
    std::vector<case_io::ReflectedTransportBoxData> const& local_boxes,
    amrex::BoxArray const& boxes, amrex::DistributionMapping const& mapping,
    FluidCellMoment const& fluid_moment,
    std::vector<CellIndex> const& affected_cells, double cell_volume);

} // namespace lbm3d::preprocess

#endif
