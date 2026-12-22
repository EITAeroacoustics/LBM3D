#ifndef LBM3D_PREPROCESS_EB_GUARDS_H_
#define LBM3D_PREPROCESS_EB_GUARDS_H_

#include <GridQuery.H>

namespace lbm3d::preprocess {

inline amrex::Box EbGuardRegion(amrex::IntVect const& cell) {
  return amrex::grow(amrex::Box(cell, cell), 2);
}

// Borrow one disjoint finest layout and its optional, monotone keep mask
// for a single geometry or coarsening pass. Rebuild after a layout change.
class EbGuards {
  amrex::BoxArray const& boxes;
  std::vector<int>* keep;
  grid::Hits hits;

  template <typename Visit> void Mark(amrex::Box const& region, Visit visit) {
    grid::Intersections(boxes, region, hits);
    for (auto const& [id, part] : hits) {
      if (keep)
        (*keep)[id] = 1;
      visit(id, part);
    }
  }

public:
  EbGuards(amrex::BoxArray const& layout, std::vector<int>* flags)
      : boxes(layout), keep(flags) {}

  // Coarsening protects every hit, including isolated route targets.
  void Protect(amrex::Box const& region) {
    Mark(region, [](int, amrex::Box const&) {});
  }

  // Geometry requires the entire guard, even when no mask is requested.
  int CoveredBox(amrex::IntVect const& cell) {
    auto const region = EbGuardRegion(cell);
    if (hits.size() == 1 && boxes[hits.front().first].contains(region))
      return hits.front().first;
    // Count clipped pieces across ranks so a covered center cannot hide a hole.
    amrex::Long covered = 0;
    int owner = -1;
    Mark(region, [&](int id, amrex::Box const& part) {
      covered += part.numPts();
      if (part.contains(cell))
        owner = id;
    });
    return covered == region.numPts() ? owner : -1;
  }
};

} // namespace lbm3d::preprocess

#endif
