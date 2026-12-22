#ifndef LBM3D_GRID_QUERY_H_
#define LBM3D_GRID_QUERY_H_

#include <AMReX_BLassert.H>
#include <AMReX_BoxArray.H>
#include <AMReX_DistributionMapping.H>
#include <AMReX_ParallelDescriptor.H>
#include <array>
#include <limits>
#include <string>
#include <utility>
#include <vector>

namespace lbm3d::grid {
using Hits = std::vector<std::pair<int, amrex::Box>>;

// Reuse the caller's scratch space and preserve AMReX's clipped boxes
// and traversal order. No periodic images are added.
inline void Intersections(amrex::BoxArray const& boxes,
                          amrex::Box const& region, Hits& hits) {
  hits.clear();
  boxes.intersections(region, hits);
}

// Validate externally supplied layouts once, before any lookup or routing.
// Sparse levels may leave holes. Each covered cell needs exactly one owner.
inline std::string CellLayoutError(amrex::BoxArray const& boxes,
                                   amrex::DistributionMapping const& mapping,
                                   amrex::Box const* domain = nullptr) {
  if (boxes.empty() || boxes.size() > std::numeric_limits<int>::max() ||
      !boxes.ixType().cellCentered() || mapping.size() != boxes.size())
    return "invalid cell-centered grid or mapping size";
  if (domain && (!domain->ok() || !domain->cellCentered()))
    return "invalid grid domain";
  int const ranks = amrex::ParallelDescriptor::NProcs();
  for (int id = 0; id < boxes.size(); ++id) {
    auto const box = boxes[id];
    if (!box.ok() || (domain && !domain->contains(box)))
      return "invalid or out-of-domain grid box " + std::to_string(id);
    if (mapping[id] < 0 || mapping[id] >= ranks)
      return "invalid grid owner for box " + std::to_string(id);
  }
  if (!boxes.isDisjoint())
    return "overlapping grid boxes";
  return {};
}

// One scratch buffer per host plan builder. Never retain an owner across
// layouts. Cached hits require a fixed, disjoint valid-cell layout.
class CellLookup {
  amrex::BoxArray const& boxes;
  Hits hits;

public:
  explicit CellLookup(amrex::BoxArray const& layout) : boxes(layout) {}

  int Find(amrex::IntVect const& iv) {
    // Adjacent samples often stay in the same disjoint valid box.
    if (!hits.empty() && boxes[hits.front().first].contains(iv))
      return hits.front().first;
    Intersections(boxes, amrex::Box(iv, iv), hits);
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(hits.size() <= 1,
                                     "Valid grid boxes must not overlap.");
    return hits.empty() ? -1 : hits.front().first;
  }

  int Find(std::array<int, 3> const& cell) {
    return Find(amrex::IntVect(cell));
  }

  int FindOwner(std::array<int, 3> const& cell,
                amrex::DistributionMapping const& mapping) {
    int const id = Find(cell);
    return id < 0 ? -1 : mapping[id];
  }

  int Owner(std::array<int, 3> const& cell,
            amrex::DistributionMapping const& mapping) {
    int const id = Find(cell);
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(id >= 0,
                                     "Cell outside the valid grid layout.");
    return mapping[id];
  }
};

// Same index space, including self. Periodic images must be shifted by
// the caller. Preserve AMReX traversal order for floating-point weights.
inline void Neighbors(amrex::BoxArray const& boxes, int id, int radius,
                      Hits& hits) {
  Intersections(boxes, amrex::grow(boxes[id], radius), hits);
}

// Return intersections in parent indices, including partial coverage.
inline void ParentOverlaps(amrex::BoxArray const& parent,
                           amrex::Box const& child, int ratio, Hits& hits) {
  Intersections(parent, amrex::coarsen(child, ratio), hits);
}
} // namespace lbm3d::grid
#endif
