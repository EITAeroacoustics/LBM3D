#ifndef LBM3D_IBM_REFLECTED_TARGET_ROWS_H_
#define LBM3D_IBM_REFLECTED_TARGET_ROWS_H_

#include <ReflectedTransportData.H>
#include <GridQuery.H>
#include <AMReX_IntVect.H>

#include <cstddef>
#include <unordered_map>
#include "ReflectedPopulationGather.H"
#include <utility>
#include <vector>

namespace amrex {
class BoxArray;
class DistributionMapping;
class Geometry;
} // namespace amrex

namespace lbm3d {
struct SurfelBoxData;
}

namespace lbm3d::ibm {

class ReflectedTargetRoutes;
namespace detail {
struct LocalReflectedSources;
}

// Sorted by physical target. Valid on the layout used by BaseCandidates.
struct ReflectedRowCandidate {
  case_io::CellIndex target;
  ReflectedPopulationGather::DirectionMask directions;
  int grid; // AMReX valid box, or -1 for a physical hole.
};

// Host setup shared by AA phases with the same layout and canonical source
// order. Destroy once both row plans have completed their volume audits.
struct ReflectedRowInputs {
  ReflectedRowInputs(
      std::vector<case_io::TransportSourceData> const& local_sources,
      std::vector<SurfelBoxData> const& local_surfel_boxes,
      ReflectedTargetRoutes const& routes, amrex::BoxArray const& boxes,
      amrex::DistributionMapping const& mapping);

  ReflectedRowInputs(detail::LocalReflectedSources const& local,
                     std::vector<SurfelBoxData> const& local_surfel_boxes,
                     std::vector<double> volumes);

  // Moving successors are phase independent. Explicit routes are owned by
  // the phase-specific AA slot rank and must be overlaid separately.
  using Candidate = ReflectedRowCandidate;
  using Candidates = std::vector<Candidate>;
  // Borrowed only by the two row builds on this exact BoxArray.
  using Neighborhoods = std::unordered_map<int, grid::Hits>;
  Candidates BaseCandidates(amrex::Geometry const& geometry,
                            amrex::BoxArray const& boxes) const;

  // BaseCandidates only unions direction masks while traversing this table.
  // It sorts the resulting cells before routing either phase.
  struct FluidCellHash {
    std::size_t operator()(case_io::CellIndex const& cell) const noexcept {
      return amrex::IntVect::hasher{}(amrex::IntVect(cell));
    }
  };
  struct Fluid {
    double volume;
    int grid;
  };
  std::unordered_map<case_io::CellIndex, Fluid, FluidCellHash> local_fluids;
  // Keep the original source directions separate from stencil additions.
  // Only source bits participate in successor and predecessor audits.
  struct RequestMasks {
    ReflectedPopulationGather::DirectionMask source, common, odd;
  };
  using Requests =
      std::unordered_map<case_io::CellIndex, RequestMasks, FluidCellHash>;
  Requests requests;
  std::vector<double> source_route_volumes;
  bool isolate_solid = false;
  // Optional compact copy from the physical row volume audit, consumed
  // immediately by the arrival plan, before releasing the route records.
  std::vector<double>* odd_volumes = nullptr;
};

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

  ReflectedTargetRows(ReflectedRowInputs const& inputs,
                      ReflectedTargetRoutes& target_routes,
                      amrex::BoxArray const& boxes,
                      amrex::DistributionMapping const& mapping,
                      amrex::Geometry const& geometry, bool old_step_even);

  ReflectedTargetRows(
      ReflectedRowInputs const& inputs, ReflectedTargetRoutes& target_routes,
      amrex::BoxArray const& boxes, amrex::DistributionMapping const& mapping,
      amrex::Geometry const& geometry, bool old_step_even,
      ReflectedRowInputs::Candidates const& candidates,
      ReflectedRowInputs::Neighborhoods* neighborhoods = nullptr);

  std::vector<ReflectedTargetRow> const& Rows() const noexcept {
    return m_rows;
  }

  // These addresses are excluded from Rows(). They carry no EB2 mass
  // and are used only by the optional solid-side boundary condition.
  struct BlockedLink {
    case_io::CellIndex slot;
    int component;
  };
  std::vector<BlockedLink> const& Blocked() const { return blocked; }

private:
  std::vector<BlockedLink> blocked;
  std::vector<ReflectedTargetRow> m_rows;
};

} // namespace lbm3d::ibm

#endif
