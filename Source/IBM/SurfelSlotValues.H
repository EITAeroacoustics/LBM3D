#ifndef LBM3D_IBM_SURFEL_SLOT_VALUES_H_
#define LBM3D_IBM_SURFEL_SLOT_VALUES_H_

#include "SurfelBounceRoutes.H"
#include "SurfelDirectPlan.H"

#include <array>
#include <vector>

namespace lbm3d::ibm {

struct SurfelSlotValue {
  std::array<int, 3> target_cell;
  int direction;
  std::array<int, 3> slot_cell;
  int slot_component;
  double population;
};

struct SurfelSlotEntry {
  SurfelSlotValue value;
  int direct_index;
  double direct_volume;
  double target_volume;
};

struct SurfelSlotPlan {
  std::vector<SurfelSlotEntry> entries;
  // Consecutive, stable-key-ordered bounce contributions for each slot.
  std::vector<int> bounce_offsets;
};

// Construct once for each AA parity and current rank mapping.
SurfelSlotPlan
BuildSurfelSlotPlan(std::vector<DirectTransportRecord> const& direct,
                    std::vector<BounceSlotMass> const& bounce_addresses,
                    bool odd_step);

// Inputs are owned by the AA slot writer. Values remain FP64 until AA encoding.
std::vector<SurfelSlotValue>
AssembleSurfelSlotValues(SurfelSlotPlan const& plan,
                         std::vector<double> const& post_collision,
                         std::vector<BounceSlotMass> const& bounce);

} // namespace lbm3d::ibm

#endif
