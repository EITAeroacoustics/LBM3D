#ifndef LBM3D_IBM_REFLECTED_TARGET_ROWS_H_
#define LBM3D_IBM_REFLECTED_TARGET_ROWS_H_

#include "ReflectedTargetRoutes.H"

#include <SurfelPackage.H>

#include <AMReX_BoxArray.H>
#include <AMReX_DistributionMapping.H>
#include <AMReX_Geometry.H>

#include <vector>

namespace lbm3d::ibm {

struct ReflectedTargetRow {
  case_io::CellIndex target_cell{};
  int outgoing_direction = 0;
  case_io::CellIndex slot_cell{};
  int slot_component = 0;
  double target_volume = 0.0;
  double explicit_volume = 0.0;
  // Range in ReflectedTargetRoutes::TargetRoutes() and Route() output.
  int first_route = 0;
  int end_route = 0;
  bool has_implicit_predecessor = false;
  case_io::CellIndex implicit_predecessor_cell{};
  double implicit_volume = 0.0;
};

// Build target-owned AA rows from the current distribution mapping. A sparse
// level may omit the AA slot of a zero-fluid candidate inside a solid hole;
// those candidates are skipped. Positive-fluid rows require a valid slot.
// Remaining zero-volume rows are discarded after closure checks, so Rows()
// contains only slots that must be written. Construction is collective across
// MPI ranks; no root rank gathers the plan.
class ReflectedTargetRows {
public:
  ReflectedTargetRows(
      std::vector<case_io::TransportSourceData> const& local_sources,
      std::vector<SurfelBoxData> const& local_surfel_boxes,
      ReflectedTargetRoutes& target_routes, amrex::BoxArray const& boxes,
      amrex::DistributionMapping const& mapping,
      amrex::Geometry const& geometry, bool old_step_even);

  std::vector<ReflectedTargetRow> const& Rows() const noexcept {
    return m_rows;
  }

  // The caller can append these cells to the source/gradient Gather request.
  // Each implicit predecessor's physical q is its row's outgoing_direction.
  std::vector<case_io::CellIndex> const& ImplicitCells() const noexcept {
    return m_implicit_cells;
  }

private:
  std::vector<ReflectedTargetRow> m_rows;
  std::vector<case_io::CellIndex> m_implicit_cells;
};

} // namespace lbm3d::ibm

#endif
