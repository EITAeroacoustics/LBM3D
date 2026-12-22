#ifndef LBM3D_BODY_LOOKUP_H_
#define LBM3D_BODY_LOOKUP_H_

#include "BodyRegion.H"
#include "GridQuery.H"
#include <AMReX_BoxList.H>
#include <utility>

namespace lbm3d::grid {

// Preserve package order so a CellLookup hit indexes the original body list.
// Anonymous and single-body plans need no spatial index.
inline amrex::BoxArray BodySupports(std::vector<BodyRegion> const& bodies) {
  if (bodies.size() < 2)
    return amrex::BoxArray();
  amrex::BoxList supports;
  for (auto const& body : bodies)
    supports.push_back(body.support);
  return amrex::BoxArray(std::move(supports));
}

// The body list must remain fixed and disjoint for the life of this plan.
class BodyLookup {
  std::vector<BodyRegion> const& bodies;
  amrex::BoxArray const supports;
  CellLookup indexed;
  int last = -1;

public:
  explicit BodyLookup(std::vector<BodyRegion> const& input)
      : bodies(input), supports(BodySupports(input)), indexed(supports) {}
  BodyLookup(BodyLookup const&) = delete;
  BodyLookup& operator=(BodyLookup const&) = delete;

  bool IsDisjoint() const { return bodies.size() < 2 || supports.isDisjoint(); }

  int Find(amrex::IntVect const& cell) {
    // With frequent body changes a direct scan of small support lists is
    // cheaper than a BoxArray hash lookup. Both paths cache the last hit.
    constexpr std::size_t direct_limit = 128;
    if (bodies.size() > direct_limit)
      return indexed.Find(cell);
    if (last >= 0 && bodies[last].support.contains(cell))
      return last;
    for (int i = 0; i < static_cast<int>(bodies.size()); ++i)
      if (i != last && bodies[i].support.contains(cell)) {
        last = i;
        return i;
      }
    return -1;
  }

  int Find(std::array<int, 3> const& cell) {
    return Find(amrex::IntVect(cell));
  }
};

} // namespace lbm3d::grid
#endif
