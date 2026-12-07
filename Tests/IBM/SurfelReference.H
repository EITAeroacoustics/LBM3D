#ifndef LBM3D_TESTS_IBM_SURFEL_REFERENCE_H_
#define LBM3D_TESTS_IBM_SURFEL_REFERENCE_H_

#include <SurfelBounce.H>
#include <SurfelSlotPlan.H>

namespace lbm3d::ibm {

// CPU references for the GPU bounce and AA slot writer contract.
struct SurfelSlotValue {
  std::array<int, 3> target_cell;
  int direction;
  double population;
};

BounceResult ComputeNoSlipBounce(std::vector<SurfelBoxData> const& local_boxes,
                                 SurfelGatherPlan const& gather_plan,
                                 std::vector<SurfelSample> const& samples,
                                 std::array<double, 3> const& moment_center);

std::vector<SurfelSlotValue>
AssembleSurfelSlotValues(SurfelSlotPlan const& plan,
                         std::vector<double> const& post_collision,
                         std::vector<BounceSlotMass> const& bounce);

} // namespace lbm3d::ibm

#endif
