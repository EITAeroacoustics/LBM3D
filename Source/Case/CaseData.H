#ifndef LBM3D_CASE_DATA_H_
#define LBM3D_CASE_DATA_H_

#include <AMReX_REAL.H>

#include <array>

namespace lbm3d {

// Periodicity is paired across an axis. Walls use stationary half-way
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

struct BodyForce {
  amrex::Real x = 0.0;
  amrex::Real y = 0.0;
  amrex::Real z = 0.0;
};

struct MacroscopicState {
  amrex::Real rho;
  amrex::Real ux;
  amrex::Real uy;
  amrex::Real uz;
};

} // namespace lbm3d

#endif
