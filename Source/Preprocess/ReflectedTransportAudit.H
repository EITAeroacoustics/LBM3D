#ifndef LBM3D_PREPROCESS_REFLECTED_TRANSPORT_AUDIT_H_
#define LBM3D_PREPROCESS_REFLECTED_TRANSPORT_AUDIT_H_

#include "ReflectedTargetPlan.H"

#include <ReflectedTransportPackage.H>

#include <AMReX_BoxArray.H>
#include <AMReX_DistributionMapping.H>

#include <deque>
#include <vector>

namespace lbm3d::preprocess {

enum class ReflectedAuditKind { Source, Target };

struct ReflectedAuditRecord {
  CellIndex cell;
  int direction;
  double volume;
  ReflectedAuditKind kind;
};

// Keep only the source identities and target volumes needed by the row audit.
// Call this before writing and releasing each assembled transport box.
void AppendReflectedAuditRecords(std::deque<ReflectedAuditRecord>& records,
                                 case_io::ReflectedTransportBoxData const& box,
                                 amrex::BoxArray const& boxes,
                                 amrex::DistributionMapping const& mapping);

// Check volume row closure for every affected physical target/direction,
// including the ordinary predecessor when it has no reflected source plan.
// Explicit target contributions and predecessor queries cross MPI directly
// between current box owners; no rank holds the full transport plan.
// Consumes the records to release their storage before MPI row queries.
void ValidateReflectedTransportRows(
    std::deque<ReflectedAuditRecord>&& records, amrex::BoxArray const& boxes,
    amrex::DistributionMapping const& mapping,
    FluidCellMoment const& fluid_moment,
    std::vector<CellIndex> const& affected_cells, double cell_volume);

} // namespace lbm3d::preprocess

#endif
