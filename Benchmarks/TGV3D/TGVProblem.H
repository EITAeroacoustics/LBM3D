#ifndef LBM3D_TGV3D_PROBLEM_H_
#define LBM3D_TGV3D_PROBLEM_H_

#include <ProblemInit.H>

namespace tgv3d {

// Validate case inputs before the solver allocates its fields.
lbm3d::ProblemInit MakeInitializer();

} // namespace tgv3d

#endif
