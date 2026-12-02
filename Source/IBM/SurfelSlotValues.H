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

// Inputs are owned by the AA slot writer and address the same parity. Each
// target population has one direct record; bounce masses are sorted by their
// stable Surfel key before summation. Values remain FP64 until AA encoding.
std::vector<SurfelSlotValue>
AssembleSurfelSlotValues(std::vector<DirectTransportRecord> const& direct,
                         std::vector<double> const& post_collision,
                         std::vector<BounceSlotMass> const& bounce,
                         bool odd_step);

} // namespace lbm3d::ibm

#endif
