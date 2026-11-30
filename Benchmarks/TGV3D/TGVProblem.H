#ifndef LBM3D_TGV3D_PROBLEM_H_
#define LBM3D_TGV3D_PROBLEM_H_

#include <Problem.H>

namespace tgv3d {

// Configure the initial field and domain boundary before solver allocation.
lbm3d::Problem MakeProblem();

} // namespace tgv3d

#endif
