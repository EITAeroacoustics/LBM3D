#ifndef LBM3D_PREPROCESS_GRID_OWNERS_H_
#define LBM3D_PREPROCESS_GRID_OWNERS_H_

#include "EbGuards.H"
#include <GridQuery.H>
#include <OwnedBoxes.H>
#include <AMReX_Geometry.H>
#include <AMReX_ParallelDescriptor.H>
#include <AMReX_Vector.H>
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

enum class EbNeighborhood { Audit, AuditAndSample };

struct EbPeers {
  std::vector<int> audit, sample;
};

// Include all owned blocks, even those without sources, so the peer graph
// is symmetric. Empty ranks keep their own slot. A single rank can use the
// default all-ranks addressing without building a list.
inline EbPeers EbNeighborRanks(amrex::FabArrayBase const& layout,
                               amrex::Geometry const& geometry,
                               EbNeighborhood need) {
  if (amrex::ParallelDescriptor::NProcs() == 1)
    return {};
  auto const& boxes = layout.boxArray();
  auto const& mapping = layout.DistributionMap();
  bool const sample = need == EbNeighborhood::AuditAndSample;
  int const self = amrex::ParallelDescriptor::MyProc();
  std::set<int> audit_peers, sample_peers;
  audit_peers.insert(self);
  if (sample)
    sample_peers.insert(self);
  GridOwners owners;
  bool const periodic_sample = sample && geometry.isAnyPeriodic();
  amrex::Vector<amrex::IntVect> shifts;
  grid::ForEachOwnedBox(layout, [&](int id) {
    // A generated flight reaches one cell. Its implicit predecessor can be
    // one cell farther. Clip each unshifted hit before merging by rank.
    auto const inner = EbTransportRegion(boxes[id]);
    auto const region = sample ? EbTransportRegion(inner) : inner;
    owners.ForEachOverlap(boxes, mapping, region,
                          [&](int rank, amrex::Box const& overlap) {
                            if (inner.intersects(overlap))
                              audit_peers.insert(rank);
                            if (sample)
                              sample_peers.insert(rank);
                          });
    if (!periodic_sample || geometry.Domain().contains(region))
      return;
    // Only sampling includes simultaneous wraps across periodic axes.
    geometry.periodicShift(geometry.Domain(), region, shifts);
    for (auto const& shift : shifts) {
      auto image = region;
      image.shift(shift);
      owners.ForEach(boxes, mapping, image, 0,
                     [&](int rank) { sample_peers.insert(rank); });
    }
  });
  return {{audit_peers.begin(), audit_peers.end()},
          {sample_peers.begin(), sample_peers.end()}};
}

} // namespace lbm3d::preprocess

#endif
