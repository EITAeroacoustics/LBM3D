#ifndef LBM3D_TGV3D_CASE_H_
#define LBM3D_TGV3D_CASE_H_

namespace lbm3d {
struct PreprocessCase;
}

namespace tgv3d {

// Configure the initial field and domain boundary before package generation.
lbm3d::PreprocessCase MakePreprocessCase();

} // namespace tgv3d

#endif
