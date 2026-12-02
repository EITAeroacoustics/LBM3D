#ifndef LBM3D_IBM_SURFEL_BOUNCE_H_
#define LBM3D_IBM_SURFEL_BOUNCE_H_

#include "SurfelGather.H"

#include <array>
#include <cstdint>
#include <vector>

namespace lbm3d::ibm {

// Mass entering one physical target population before division by its fluid
// volume. The surface identity gives a stable key for later AA writeback.
struct BounceContribution {
  std::uint64_t triangle_id;
  std::array<int, 3> surfel_cell;
  std::array<int, 3> target_cell;
  int incoming_direction;
  int outgoing_direction;
  double mass;
};

struct BounceResult {
  std::vector<BounceContribution> contributions;
  std::array<double, 3> body_impulse{};
  std::array<double, 3> body_torque_impulse{};
  double incoming_mass = 0.0;
  double outgoing_mass = 0.0;
  double maximum_direction_mass_residual = 0.0;
};

// First-order fixed no-slip volume bounce. This is the conservative baseline;
// cut-cell accuracy and velocity-difference scatter still require validation.
BounceResult ComputeNoSlipBounce(std::vector<SurfelBoxData> const& local_boxes,
                                 SurfelGatherPlan const& gather_plan,
                                 std::vector<SurfelSample> const& samples,
                                 std::array<double, 3> const& moment_center);

} // namespace lbm3d::ibm

#endif
