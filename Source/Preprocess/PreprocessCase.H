#ifndef LBM3D_PREPROCESS_CASE_H_
#define LBM3D_PREPROCESS_CASE_H_

#include <CaseData.H>

#include "SurfelGeneration.H"

#include <functional>
#include <vector>

namespace amrex {
class Geometry;
}

namespace lbm3d {

class InitialMacroWriter;

struct PreprocessCase {
  std::function<void(InitialMacroWriter&)> initial_condition;
  std::function<std::vector<preprocess::SurfaceTriangle>(
      amrex::Geometry const&)>
      surface_triangles;
  BoundaryConditions boundary;
  BodyForce uniform_body_force;
};

} // namespace lbm3d

#endif
