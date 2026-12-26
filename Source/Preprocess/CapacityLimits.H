#ifndef LBM3D_PREPROCESS_CAPACITY_LIMITS_H_
#define LBM3D_PREPROCESS_CAPACITY_LIMITS_H_

#include "EbSubdivisions.H"
#include <RefinementBoxLimits.H>
#include <AMReX_BLassert.H>
#include <mpi.h>

#include <cstdint>
#include <limits>
#include <stdexcept>

namespace lbm3d::preprocess {

// One independent InitialMacros archive per level, four components, no ghosts.
// The global offset is a byte offset, not a cell or component count.
inline constexpr std::uint64_t MacroCellBytes = 4 * sizeof(amrex::Real);

inline bool MacroFieldFits(amrex::Long cells) {
  return cells > 0 &&
         static_cast<std::uint64_t>(cells) <=
             std::numeric_limits<MPI_Offset>::max() / MacroCellBytes;
}

// Necessary bound for fully covered rectangles only. Points spaced limit[d]
// apart cannot share a block. Clustering may still generate more blocks.
inline bool MinimumBoxesFit(amrex::Box const& region,
                            amrex::IntVect const& limit) {
  if (!region.ok())
    return false;
  int remaining = std::numeric_limits<int>::max();
  for (int d = 0; d < 3; ++d) {
    if (limit[d] <= 0)
      return false;
    remaining /= 1 + (region.length(d) - 1) / limit[d];
  }
  return remaining > 0;
}

// For a disjoint union, independent rectangle bounds cannot be added.
// Even perfectly packed blocks must have room for the union's total cells.
inline bool UnionVolumeFits(amrex::Long cells, amrex::IntVect const& limit) {
  if (cells <= 0)
    return false;
  for (int d = 0; d < 3; ++d) {
    if (limit[d] <= 0)
      return false;
    cells = 1 + (cells - 1) / limit[d];
  }
  return cells <= std::numeric_limits<int>::max();
}

// Facet IDs address the entire EB2 lattice, including unallocated regions.
// Retain room for the same tile and ghost arithmetic as the surface reader.
inline int CheckedEbScale(amrex::Box const& domain, int levels_to_finest,
                          int subdivisions) {
  if (levels_to_finest < 0 || levels_to_finest > 16 ||
      !ValidEbSubdivisions(subdivisions))
    throw std::invalid_argument("EB2 requires at most 16 refinements and "
                                "surface.eb_subdivisions = 2, 4 or 8.");
  int const scale = subdivisions * (1 << levels_to_finest);
  if (!grid::CanRefine(domain, scale))
    throw std::invalid_argument(
        "EB2 subcell domain exceeds AMReX index or point-count range.");
  for (int d = 0; d < 3; ++d)
    if (domain.smallEnd(d) != 0 ||
        domain.length(d) > (std::numeric_limits<int>::max() - 64) / scale)
      throw std::invalid_argument("EB2 requires addressable lattice "
                                  "coordinates and one L0 cell of clearance.");
  return scale;
}

// A level cell spans both a fixed number of finest transport cells and
// a fixed number of EB subcells along each axis. Validate before refining
// any coordinates. Moving down the 2:1 hierarchy needs only integer halves.
class EbLevelScale {
public:
  EbLevelScale(amrex::Box const& domain, int levels_to_finest, int subdivisions)
      : ratio_(CheckedEbScale(domain, levels_to_finest, subdivisions)),
        finest_per_cell_(ratio_ / subdivisions) {}

  int SubcellsPerCell() const noexcept { return ratio_; }

  EbLevelScale Finer() const noexcept {
    AMREX_ASSERT(finest_per_cell_ > 1);
    auto next = *this;
    next.ratio_ /= 2;
    next.finest_per_cell_ /= 2;
    return next;
  }

  amrex::Box FromFinest(amrex::Box const& cells) const {
    return amrex::coarsen(cells, finest_per_cell_);
  }

  // Routing and solid classification must agree on the EB lattice center.
  bool IsCenter(int coordinate) const noexcept {
    return coordinate % ratio_ == ratio_ / 2;
  }
  amrex::IntVect Center(amrex::IntVect const& cell) const {
    return cell * ratio_ + amrex::IntVect(ratio_ / 2);
  }

private:
  int ratio_, finest_per_cell_;
};

} // namespace lbm3d::preprocess
#endif
