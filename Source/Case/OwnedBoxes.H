#ifndef LBM3D_OWNED_BOXES_H_
#define LBM3D_OWNED_BOXES_H_

#include <AMReX_FabArrayBase.H>
#include <AMReX_ParallelDescriptor.H>
#include <cstddef>
#include <span>

namespace lbm3d::grid {

// Borrow contiguous LayoutData slots in IndexArray order. An lvalue
// keeps the layout alive and determines whether its elements are writable.
// This is the full local range, including team slots if present.
template <class Layout> auto LocalSlots(Layout& layout) {
  return std::span(layout.data(),
                   static_cast<std::size_t>(layout.local_size()));
}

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

} // namespace lbm3d::grid

#endif
