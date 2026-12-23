#ifndef LBM3D_EB_GEOMETRY_H_
#define LBM3D_EB_GEOMETRY_H_

#include "EbSurface.H"
#include <EbTransportData.H>
#include <SurfelData.H>
#include <AMReX_LayoutData.H>
#include <cstddef>
#include <functional>
#include <span>
#include <utility>
#include <vector>

namespace lbm3d::preprocess {

namespace detail {
// One contiguous range in IndexArray order for construction, borrowing
// and transfer. Preserve the constness of the layout's data pointer.
template <typename Layout> auto EbBlockSlots(Layout& layout) {
  return std::span(layout.data(),
                   static_cast<std::size_t>(layout.local_size()));
}
} // namespace detail

// Borrow the local slots until the layout is released.
template <typename Block>
std::span<Block const> LocalEbBlocks(amrex::LayoutData<Block> const& blocks) {
  return detail::EbBlockSlots(blocks);
}

// The package writer owns a vector. Transfer each block's variable-length
// storage and release the layout before the writer starts using it.
template <typename Block>
std::vector<Block> TakeEbBlocks(amrex::LayoutData<Block>&& blocks) {
  auto owner = std::move(blocks);
  auto const slots = detail::EbBlockSlots(owner);
  std::vector<Block> result;
  result.reserve(slots.size());
  for (auto& block : slots)
    result.push_back(std::move(block));
  return result;
}

// Inspect each local finest block, including inactive ones. The references
// are valid only for the duration of the synchronous callback.
void VisitFinestEbBlocks(
    EbSurface const& surface, amrex::AmrMesh const& mesh,
    std::function<void(SurfelBoxData const&, case_io::EbBlock const&)> const&
        visit);

// Only the finest level defines transport plans. Their local slots
// follow the geometry layout, including boxes outside the active region.
amrex::LayoutData<SurfelBoxData>
BuildEbGeometry(EbSurface const& surface, int levels_to_finest,
                amrex::BoxArray const& boxes,
                amrex::DistributionMapping const& mapping,
                amrex::Geometry const& geometry, amrex::BoxArray const* covered,
                amrex::LayoutData<case_io::EbBlock>& plans);

} // namespace lbm3d::preprocess
#endif
