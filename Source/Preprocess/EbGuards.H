#ifndef LBM3D_PREPROCESS_EB_GUARDS_H_
#define LBM3D_PREPROCESS_EB_GUARDS_H_

#include <GridQuery.H>
#include <AMReX_BoxList.H>
#include <AMReX_Vector.H>
#include <algorithm>

namespace lbm3d::preprocess {

// A flight moves at most one transport cell, including on the EB subgrid.
// Use the same footprint for candidate selection, halos and audit peers.
inline constexpr int eb_transport_reach = 1;

inline constexpr int EbTransportHalo(int subdivisions) noexcept {
  return eb_transport_reach * subdivisions;
}

inline amrex::Box EbTransportRegion(amrex::Box const& box,
                                    int subdivisions = 1) noexcept {
  return amrex::grow(box, EbTransportHalo(subdivisions));
}

inline constexpr int eb_guard_radius = 2;

inline amrex::Box EbGuardRegion(amrex::Box const& region) {
  return amrex::grow(region, eb_guard_radius);
}

inline amrex::Box EbGuardRegion(amrex::IntVect const& cell) {
  return EbGuardRegion(amrex::Box(cell, cell));
}

// For centers in this tile, the expanded tile contains every guard. A
// guard touches a gap exactly when its center lies in the expanded gap.
class EbTileGuards {
  amrex::BoxList gaps;

public:
  EbTileGuards(amrex::BoxArray const& boxes, int home_id,
               amrex::Box const& tile) {
    auto const support = EbGuardRegion(tile);
    if (boxes[home_id].contains(support))
      return;
    boxes.complementIn(gaps, support);
    for (auto& gap : gaps.data())
      gap.grow(eb_guard_radius);
  }

  bool Covers(amrex::IntVect const& cell) const {
    return std::none_of(
        gaps.data().begin(), gaps.data().end(),
        [&](amrex::Box const& gap) { return gap.contains(cell); });
  }
};

// One byte per global box. A mark on any rank protects the box.
using EbGuardFlags = amrex::Vector<unsigned char>;

// Borrow one disjoint finest layout and its optional, monotone keep mask
// for a single geometry or coarsening pass. Rebuild after a layout change.
class EbGuards {
  amrex::BoxArray const& boxes;
  EbGuardFlags* keep;
  grid::Hits hits;

  void Mark(int id) {
    if (keep)
      (*keep)[id] = 1;
  }

public:
  EbGuards(amrex::BoxArray const& layout, EbGuardFlags* flags)
      : boxes(layout), keep(flags) {}

  // Borrow the clipped pieces until the next query on this layout.
  grid::Hits const& Overlaps(amrex::Box const& region) {
    grid::Intersections(boxes, region, hits);
    return hits;
  }

  // Coarsening protects every hit, including isolated route targets.
  void Protect(amrex::Box const& region) {
    for (auto const& hit : Overlaps(region))
      Mark(hit.first);
  }

  // The query must enclose the entire guard. A wider routing footprint
  // must neither protect extra blocks nor compensate for gaps in the guard.
  int CoveredBox(amrex::IntVect const& cell, grid::Hits const& candidates) {
    auto const region = EbGuardRegion(cell);
    amrex::Long remaining = region.numPts();
    int owner = -1;
    for (auto const& [id, part] : candidates) {
      auto const clipped = part & region;
      if (!clipped.ok())
        continue;
      Mark(id);
      if (part.contains(cell))
        owner = id;
      remaining -= clipped.numPts();
      if (remaining == 0)
        return owner;
    }
    return -1;
  }

  int CoveredBox(amrex::IntVect const& cell) {
    auto const region = EbGuardRegion(cell);
    if (hits.size() == 1 && boxes[hits.front().first].contains(region)) {
      // A previous routing query alone does not imply a guard mark.
      Mark(hits.front().first);
      return hits.front().first;
    }
    return CoveredBox(cell, Overlaps(region));
  }
};

} // namespace lbm3d::preprocess

#endif
