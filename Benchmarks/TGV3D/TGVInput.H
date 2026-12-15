#ifndef LBM3D_TGV3D_INPUT_H_
#define LBM3D_TGV3D_INPUT_H_

#include <CaseRegistry.H>

namespace tgv3d {
inline lbm3d::preprocess::InitialOptions
ReadInitialOptions(lbm3d::input::OptionReader& options,
                   lbm3d::input::Entry const&, bool) {
  options.Read("initial.velocity_amplitude", "tgv.U0").NumberAt<double>();
  return lbm3d::preprocess::RequiredFaces{"periodic", "periodic", "periodic"};
}
} // namespace tgv3d
#endif
