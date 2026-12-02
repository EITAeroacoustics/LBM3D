#ifndef LBM3D_PREPROCESS_CASE_H_
#define LBM3D_PREPROCESS_CASE_H_

#include <CaseData.H>

#include <functional>

namespace lbm3d {

class InitialMacroWriter;

struct PreprocessCase {
  std::function<void(InitialMacroWriter&)> initial_condition;
  BoundaryConditions boundary;
  BodyForce uniform_body_force;
};

} // namespace lbm3d

#endif
