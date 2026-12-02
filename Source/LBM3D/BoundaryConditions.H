#ifndef LBM3D_BOUNDARY_CONDITIONS_H_
#define LBM3D_BOUNDARY_CONDITIONS_H_

#include <array>

namespace lbm3d {

// Periodicity is paired across an axis. A wall is stationary half-way
// bounce-back at either physical face.
enum class BoundaryCondition { Periodic, NoSlipWall };

struct BoundaryConditions {
  std::array<BoundaryCondition, 3> lo{BoundaryCondition::Periodic,
                                      BoundaryCondition::Periodic,
                                      BoundaryCondition::Periodic};
  std::array<BoundaryCondition, 3> hi{BoundaryCondition::Periodic,
                                      BoundaryCondition::Periodic,
                                      BoundaryCondition::Periodic};
};

} // namespace lbm3d

#endif
