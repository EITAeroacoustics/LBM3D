#ifndef LBM3D_SOLVER_PARAMETERS_H_
#define LBM3D_SOLVER_PARAMETERS_H_

#include <AMReX_REAL.H>

namespace lbm3d {

struct SolverParameters {
  amrex::Real nu;
};

} // namespace lbm3d

#endif
