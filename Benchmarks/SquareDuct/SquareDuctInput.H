#ifndef LBM3D_SQUAREDUCT_INPUT_H_
#define LBM3D_SQUAREDUCT_INPUT_H_

#include <CaseRegistry.H>

namespace square_duct {
inline lbm3d::preprocess::InitialOptions
ReadInitialOptions(lbm3d::input::OptionReader& options,
                   lbm3d::input::Entry const& type, bool refined) {
  if (refined)
    type.Fail("fixed refinement does not support body force");
  options.Read("force.density_y", "duct.force_y").Positive();
  return lbm3d::preprocess::RequiredFaces{"no_slip_wall", "periodic",
                                          "no_slip_wall"};
}
} // namespace square_duct
#endif
