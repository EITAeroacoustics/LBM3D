#ifndef LBM3D_PREPROCESS_GRID_OWNERS_H_
#define LBM3D_PREPROCESS_GRID_OWNERS_H_

#include <GridQuery.H>

namespace lbm3d::preprocess {

// One scratch buffer per routing pass. Visit the owner of each intersecting
// box in AMReX order. Callers union ranks across regions or levels and decide
// whether to include self. Any periodic shifts belong to the caller.
class GridOwners {
  grid::Hits hits;

public:
  template <typename Visit>
  void ForEach(amrex::BoxArray const& boxes,
               amrex::DistributionMapping const& mapping,
               amrex::Box const& region, int radius, Visit visit) {
    grid::Intersections(boxes, amrex::grow(region, radius), hits);
    for (auto const& hit : hits)
      visit(mapping[hit.first]);
  }
};

} // namespace lbm3d::preprocess

#endif
