#ifndef LBM3D_ODD_BOUNDARY_LINKS_H_
#define LBM3D_ODD_BOUNDARY_LINKS_H_

#include <D3Q19.H>
#include <AMReX_BoxList.H>
#include <AMReX_Geometry.H>

namespace lbm3d::detail {
// At an odd completed step the physical value at x in direction q lives
// at x-cq, in the opposite slot. Exterior boundary closure may write that
// slot in the receiving FAB's ghost, independently of the sender's copy.
// Preserve iteration order: the checkpoint payload uses the same traversal.
template <typename Visit>
void VisitOddBoundaryLinks(amrex::Box const& box, amrex::Geometry const& geom,
                           Visit visit) {
  if (geom.isAllPeriodic())
    return;
  auto inner = geom.Domain();
  for (int d = 0; d < 3; ++d)
    if (!geom.isPeriodic(d))
      inner.grow(d, -1);
  amrex::BoxList faces;
  if (inner.ok())
    faces = amrex::boxDiff(box, inner);
  else
    faces.push_back(box);
  for (int q = 0; q < d3q19::ndir; ++q) {
    int slot = d3q19::opposite[q];
    amrex::IntVect delta(d3q19::cx[slot], d3q19::cy[slot], d3q19::cz[slot]);
    for (auto const& face : faces) {
      auto outside = amrex::boxDiff(amrex::shift(face, delta), box);
      for (auto const& region : outside) {
        visit(region, slot);
      }
    }
  }
}

} // namespace lbm3d::detail
#endif
