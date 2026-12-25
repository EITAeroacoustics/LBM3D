#ifndef LBM3D_WALL_OBSERVATION_H_
#define LBM3D_WALL_OBSERVATION_H_
#include <array>
namespace lbm3d::ibm {
// One contribution per receiving job before reduction by EB2 patch. Forces
// on the solid, normalized by the fine dt, using unit-density gauge pressure.
struct WallObservation {
  std::array<int, 3> patch, source;
  std::array<double, 3> normal, velocity, pressure, traction, target,
      static_force, force;
  double area, distance, density, reference, friction, yplus, reference_yplus;
  double gradient, beta, blend, root;
  bool partner;
};
} // namespace lbm3d::ibm
#endif
