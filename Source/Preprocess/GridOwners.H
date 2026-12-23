#ifndef LBM3D_PREPROCESS_GRID_OWNERS_H_
#define LBM3D_PREPROCESS_GRID_OWNERS_H_

#include "EbGuards.H"
#include <GridQuery.H>
#include <AMReX_FabArrayBase.H>
#include <AMReX_Geometry.H>
#include <AMReX_ParallelDescriptor.H>
#include <array>
#include <set>
#include <vector>

namespace lbm3d::preprocess {

// IndexArray can include team peers. Visit only owned global box IDs in
// local order, without holding an MFIter across the callback's EB2 work.
template <class Visit>
void ForEachOwnedBox(amrex::FabArrayBase const& layout, Visit visit) {
  auto const& mapping = layout.DistributionMap();
  int const rank = amrex::ParallelDescriptor::MyProc();
  for (int id : layout.IndexArray())
    if (mapping[id] == rank)
      visit(id);
}

// Bind one source block in a fixed, disjoint layout. Only misses reach the
// fallback, so its cached box never duplicates the home containment check.
class BlockCellLookup {
  int home_id;
  amrex::Box home;
  grid::CellLookup outside;

public:
  BlockCellLookup(amrex::BoxArray const& boxes, int hint)
      : home_id(hint >= 0 && hint < boxes.size() ? hint : -1), outside(boxes) {
    if (home_id >= 0)
      home = boxes[home_id];
  }

  int Find(std::array<int, 3> const& cell) {
    amrex::IntVect const iv(cell);
    return home_id >= 0 && home.contains(iv) ? home_id : outside.Find(iv);
  }

  int FindOwner(std::array<int, 3> const& cell,
                amrex::DistributionMapping const& mapping) {
    int const id = Find(cell);
    return id < 0 ? -1 : mapping[id];
  }
};

// One scratch buffer per routing pass. Visit the owner of each intersecting
// box in AMReX order. Callers union ranks across regions or levels and decide
// whether to include self. Any periodic shifts belong to the caller.
class GridOwners {
  grid::Hits hits;

public:
  template <typename Visit>
  void ForEachOverlap(amrex::BoxArray const& boxes,
                      amrex::DistributionMapping const& mapping,
                      amrex::Box const& region, Visit visit) {
    grid::Intersections(boxes, region, hits);
    for (auto const& hit : hits)
      visit(mapping[hit.first], hit.second);
  }

  template <typename Visit>
  void ForEach(amrex::BoxArray const& boxes,
               amrex::DistributionMapping const& mapping,
               amrex::Box const& region, int radius, Visit visit) {
    ForEachOverlap(boxes, mapping, amrex::grow(region, radius),
                   [&](int rank, amrex::Box const&) { visit(rank); });
  }
};

enum class EbNeighborhood { Audit, Sample, Both };

struct EbPeers {
  std::vector<int> audit, sample;
};

// Include all owned blocks, even those without sources, so the peer graph
// is symmetric. Empty ranks keep their own slot. A single rank can use the
// default all-ranks addressing without building a list.
template <typename Blocks>
EbPeers EbNeighborRanks(amrex::BoxArray const& boxes,
                        amrex::DistributionMapping const& mapping,
                        Blocks const& local_blocks,
                        amrex::Geometry const& geometry,
                        EbNeighborhood need = EbNeighborhood::Both) {
  if (amrex::ParallelDescriptor::NProcs() == 1)
    return {};
  bool const audit = need != EbNeighborhood::Sample;
  bool const sample = need != EbNeighborhood::Audit;
  int const self = amrex::ParallelDescriptor::MyProc();
  std::set<int> audit_peers, sample_peers;
  if (audit)
    audit_peers.insert(self);
  if (sample)
    sample_peers.insert(self);
  GridOwners owners;
  std::vector<amrex::IntVect> shifts;
  if (sample)
    shifts = geometry.periodicity().shiftIntVect();
  for (auto const& block : local_blocks) {
    // A generated flight reaches one cell. Its implicit predecessor can be
    // one cell farther. Clip each unshifted hit before merging by rank.
    auto const inner = EbTransportRegion(boxes[block.box_id]);
    auto const region = sample ? EbTransportRegion(inner) : inner;
    owners.ForEachOverlap(boxes, mapping, region,
                          [&](int rank, amrex::Box const& overlap) {
                            if (audit && inner.intersects(overlap))
                              audit_peers.insert(rank);
                            if (sample)
                              sample_peers.insert(rank);
                          });
    if (!sample || geometry.Domain().contains(region))
      continue;
    // Only sampling includes simultaneous wraps across periodic axes.
    for (auto const& shift : shifts) {
      if (shift == amrex::IntVect(0))
        continue;
      auto image = region;
      image.shift(shift);
      if (image.intersects(geometry.Domain()))
        owners.ForEach(boxes, mapping, image, 0,
                       [&](int rank) { sample_peers.insert(rank); });
    }
  }
  return {{audit_peers.begin(), audit_peers.end()},
          {sample_peers.begin(), sample_peers.end()}};
}

} // namespace lbm3d::preprocess

#endif
