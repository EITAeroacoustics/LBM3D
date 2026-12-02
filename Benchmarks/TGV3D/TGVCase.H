#ifndef LBM3D_TGV3D_CASE_H_
#define LBM3D_TGV3D_CASE_H_

#include <CaseDefinition.H>

namespace tgv3d {

// Configure the initial field and domain boundary before solver allocation.
lbm3d::CaseDefinition MakeCaseDefinition();

} // namespace tgv3d

#endif
