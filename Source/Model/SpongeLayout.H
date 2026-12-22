#ifndef LBM3D_SPONGE_LAYOUT_H_
#define LBM3D_SPONGE_LAYOUT_H_

#include <AMReX_BoxArray.H>
#include <AMReX_DistributionMapping.H>

#include <utility>
#include <vector>

namespace lbm3d {

// One scratch buffer per pass. Resolve geometry only, since the owners
// and local FAB indices can change on each read or repartition.
class SpongeParentLookup {
public:
  explicit SpongeParentLookup(amrex::BoxArray const& base) : m_base(base) {}

  int Find(amrex::Box const& patch) {
    m_hits.clear();
    m_base.intersections(patch, m_hits);
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
        m_hits.size() == 1 && m_hits.front().second == patch,
        "Each sponge patch must be inside one base box.");
    return m_hits.front().first;
  }

private:
  amrex::BoxArray m_base;
  std::vector<std::pair<int, amrex::Box>> m_hits;
};

// BuildSpongeLayout clips each patch to one valid base box. The BoxArray
// shares AMReX storage, but no rank assignment survives a new partition.
struct SpongeLayout {
  amrex::BoxArray boxes;
  amrex::BoxArray base_boxes;

  int ParentIndex(int patch) const {
    return SpongeParentLookup(base_boxes).Find(boxes[patch]);
  }

  template <class Visit> void ForEachPatch(Visit&& visit) const {
    SpongeParentLookup parents(base_boxes);
    for (int i = 0; i < boxes.size(); ++i)
      visit(i, parents.Find(boxes[i]));
  }

  amrex::DistributionMapping
  Mapping(amrex::DistributionMapping const& base) const {
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
        base_boxes.size() == base.size(),
        "Sponge parent layout and mapping have different sizes.");
    auto mapping =
        amrex::MakeSimilarDM(boxes, base_boxes, base, amrex::IntVect(0));
    ForEachPatch([&](int patch, int parent) {
      AMREX_ALWAYS_ASSERT(mapping[patch] == base[parent]);
    });
    return mapping;
  }
};

} // namespace lbm3d

#endif
