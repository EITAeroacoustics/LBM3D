#ifndef LBM3D_SPONGE_LAYOUT_H_
#define LBM3D_SPONGE_LAYOUT_H_

#include <AMReX_BoxArray.H>
#include <AMReX_DistributionMapping.H>

namespace lbm3d {

// BuildSpongeLayout clips each patch to one valid base box. The BoxArray
// shares AMReX storage, but no rank assignment survives a new partition.
struct SpongeLayout {
  amrex::BoxArray boxes;
  amrex::BoxArray base_boxes;

  int ParentIndex(int patch) const {
    auto const hits = base_boxes.intersections(boxes[patch]);
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
        hits.size() == 1 && hits.front().second == boxes[patch],
        "Each sponge patch must be inside one base box.");
    return hits.front().first;
  }

  amrex::DistributionMapping
  Mapping(amrex::DistributionMapping const& base) const {
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
        base_boxes.size() == base.size(),
        "Sponge parent layout and mapping have different sizes.");
    auto mapping =
        amrex::MakeSimilarDM(boxes, base_boxes, base, amrex::IntVect(0));
    for (int i = 0; i < boxes.size(); ++i)
      AMREX_ALWAYS_ASSERT(mapping[i] == base[ParentIndex(i)]);
    return mapping;
  }
};

} // namespace lbm3d

#endif
