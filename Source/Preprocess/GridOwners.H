#ifndef LBM3D_PREPROCESS_GRID_OWNERS_H_
#define LBM3D_PREPROCESS_GRID_OWNERS_H_

#include <GridQuery.H>
#include <AMReX_Geometry.H>
#include <AMReX_ParallelDescriptor.H>
#include <set>
#include <vector>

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

// Include all owned blocks, even those without sources, so the peer graph
// is symmetric. Empty ranks keep their own slot. A single rank can use the
// default all-ranks addressing without building a list.
template <typename Blocks>
std::vector<int> NeighborRanks(amrex::BoxArray const& boxes,
                               amrex::DistributionMapping const& mapping,
                               Blocks const& local_blocks, int radius,
                               amrex::Geometry const* periodic = nullptr) {
  if (amrex::ParallelDescriptor::NProcs() == 1)
    return {};
  std::set<int> peers{amrex::ParallelDescriptor::MyProc()};
  GridOwners owners;
  auto add = [&](int rank) { peers.insert(rank); };
  std::vector<amrex::IntVect> shifts;
  if (periodic)
    shifts = periodic->periodicity().shiftIntVect();
  for (auto const& block : local_blocks) {
    auto const region = amrex::grow(boxes[block.box_id], radius);
    owners.ForEach(boxes, mapping, region, 0, add);
    if (!periodic || periodic->Domain().contains(region))
      continue;
    // Include simultaneous wraps across periodic axes.
    for (auto const& shift : shifts) {
      if (shift == amrex::IntVect(0))
        continue;
      auto image = region;
      image.shift(shift);
      if (image.intersects(periodic->Domain()))
        owners.ForEach(boxes, mapping, image, 0, add);
    }
  }
  return {peers.begin(), peers.end()};
}

} // namespace lbm3d::preprocess

#endif
