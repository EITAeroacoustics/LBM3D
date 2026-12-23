#ifndef LBM3D_EB_GEOMETRY_H_
#define LBM3D_EB_GEOMETRY_H_

#include "EbSurface.H"
#include <EbTransportData.H>
#include <SurfelData.H>
#include <AMReX_LayoutData.H>
#include <cstddef>
#include <span>
#include <utility>
#include <vector>

namespace lbm3d::preprocess {

// Borrow the local slots in IndexArray order until the layout is released.
template <typename Block>
std::span<Block const> LocalEbBlocks(amrex::LayoutData<Block> const& blocks) {
  return {blocks.data(), static_cast<std::size_t>(blocks.local_size())};
}

// The package writer owns a vector. Transfer each block's variable-length
// storage and release the layout before the writer starts using it.
template <typename Block>
std::vector<Block> TakeEbBlocks(amrex::LayoutData<Block>&& blocks) {
  auto owner = std::move(blocks);
  std::vector<Block> result;
  result.reserve(owner.local_size());
  for (int slot = 0; slot < owner.local_size(); ++slot)
    result.push_back(std::move(owner.data()[slot]));
  return result;
}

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
