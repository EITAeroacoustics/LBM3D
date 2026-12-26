#ifndef LBM3D_SPONGE_DATA_H_
#define LBM3D_SPONGE_DATA_H_

#include "SpongeLayout.H"
#include "BoundaryConditions.H"

#include <AMReX_BoxList.H>
#include <AMReX_REAL.H>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <vector>

namespace lbm3d {

// All boxes and profile distances use level-0 cell indices. The selected
// outer side has maximum strength; the opposite side has the weakest value.
struct SpongeRegion {
  amrex::Box cells;
  int normal_axis = 0;
  bool upper_side = false;
  amrex::Real maximum_strength = 0.0;
};

struct SpongeDefinition {
  std::vector<SpongeRegion> regions;
};

inline bool SpongeDefinitionValid(SpongeDefinition const& definition,
                                  amrex::Box const& domain) {
  if (definition.regions.empty()) {
    return false;
  }
  std::array<std::array<int, 2>, 3> widths{};
  for (SpongeRegion const& region : definition.regions) {
    if (!region.cells.ok() || !domain.contains(region.cells) ||
        region.normal_axis < 0 || region.normal_axis >= 3 ||
        !std::isfinite(region.maximum_strength) ||
        region.maximum_strength <= 0.0) {
      return false;
    }
    int const axis = region.normal_axis;
    int const side = region.upper_side ? 1 : 0;
    if (widths[axis][side] != 0 ||
        (side == 0 ? region.cells.smallEnd(axis) != domain.smallEnd(axis)
                   : region.cells.bigEnd(axis) != domain.bigEnd(axis))) {
      return false;
    }
    for (int transverse = 0; transverse < 3; ++transverse) {
      if (transverse != axis &&
          (region.cells.smallEnd(transverse) != domain.smallEnd(transverse) ||
           region.cells.bigEnd(transverse) != domain.bigEnd(transverse))) {
        return false;
      }
    }
    widths[axis][side] = region.cells.length(axis);
  }
  // Opposite layers on one axis leave at least one interior cell. Layers
  // attached to different axes may overlap at edges and corners.
  for (int axis = 0; axis < 3; ++axis) {
    if (std::int64_t{widths[axis][0]} + widths[axis][1] >=
        domain.length(axis)) {
      return false;
    }
  }
  return true;
}

inline bool SpongeFaceAllowed(BoundaryConditions const& boundary, int axis,
                              bool upper_side) {
  if (axis < 0 || axis >= 3)
    return false;
  auto const face = upper_side ? boundary.hi[axis] : boundary.lo[axis];
  if (axis == 0)
    return face == (upper_side ? BoundaryCondition::DensityOutlet
                               : BoundaryCondition::VelocityInlet);
  return face == BoundaryCondition::FarField ||
         (face == BoundaryCondition::Symmetry &&
          boundary.lo[0] == BoundaryCondition::VelocityInlet &&
          boundary.hi[0] == BoundaryCondition::DensityOutlet &&
          boundary.reference_velocity[axis] == 0.0);
}

inline bool SpongeFacesMatchBoundary(SpongeDefinition const& definition,
                                     BoundaryConditions const& boundary) {
  for (SpongeRegion const& region : definition.regions) {
    if (!SpongeFaceAllowed(boundary, region.normal_axis, region.upper_side))
      return false;
  }
  return true;
}

inline amrex::Real SpongeStrengthAt(SpongeDefinition const& definition, int i,
                                    int j, int k) {
  int const cell[3] = {i, j, k};
  amrex::Real squared_strength = 0.0;
  amrex::Real local_maximum = 0.0;
  for (SpongeRegion const& region : definition.regions) {
    if (region.cells.contains(amrex::IntVect(AMREX_D_DECL(i, j, k)))) {
      local_maximum = std::max(local_maximum, region.maximum_strength);
      int const axis = region.normal_axis;
      amrex::Real const width = region.cells.length(axis);
      amrex::Real const distance =
          region.upper_side ? cell[axis] - region.cells.smallEnd(axis) + 1
                            : region.cells.bigEnd(axis) - cell[axis] + 1;
      amrex::Real const position = distance / width;
      amrex::Real const strength =
          region.maximum_strength * position * position;
      squared_strength += strength * strength;
    }
  }
  return std::min(local_maximum, std::sqrt(squared_strength));
}

namespace sponge_detail {
// A patch belongs to exactly one parent. Preflight counts these same
// disjoint pieces without building a second layout. Keep AMReX patch order.
template <class Visit>
void ForEachSpongePatch(amrex::Box const& parent,
                        SpongeDefinition const& definition, Visit&& visit) {
  amrex::BoxList candidates;
  for (SpongeRegion const& region : definition.regions) {
    amrex::Box const overlap = parent & region.cells;
    if (overlap.ok())
      candidates.push_back(overlap);
  }
  for (amrex::Box const& patch : amrex::removeOverlap(candidates))
    visit(patch);
}
} // namespace sponge_detail

inline SpongeLayout BuildSpongeLayout(amrex::BoxArray const& base_boxes,
                                      SpongeDefinition const& definition) {
  amrex::BoxList patches;
  for (int base = 0; base < base_boxes.size(); ++base) {
    sponge_detail::ForEachSpongePatch(
        base_boxes[base], definition,
        [&](amrex::Box const& patch) { patches.push_back(patch); });
  }
  return {amrex::BoxArray(std::move(patches)), base_boxes};
}

} // namespace lbm3d

#endif
