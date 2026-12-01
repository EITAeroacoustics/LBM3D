#ifndef LBM3D_PROBLEM_H_
#define LBM3D_PROBLEM_H_

#include "ProblemInit.H"

namespace lbm3d {

// The case selects a boundary condition; the solver implements and validates
// only the boundary conditions supported by its current AA advance.
enum class BoundaryCondition { Periodic };

struct Problem {
  ProblemInit initialize;
  BoundaryCondition boundary = BoundaryCondition::Periodic;
};

} // namespace lbm3d

#endif
