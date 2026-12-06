#ifndef LBM3D_PREPROCESS_CASE_H_
#define LBM3D_PREPROCESS_CASE_H_

#include <CaseData.H>

#include "SurfelTypes.H"

#include <functional>
#include <vector>

namespace amrex {
class Geometry;
}

namespace lbm3d {

class InitialMacroWriter;

struct PreprocessCase {
  std::function<void(InitialMacroWriter&)> initial_condition;
  // Each rank constructs the complete closed surface for its local boxes.
  std::function<std::vector<preprocess::SurfaceTriangle>(
      amrex::Geometry const&)>
      surface_triangles;
  BoundaryConditions boundary;
  BodyForce uniform_body_force;
  // Preserve an explicit two-sided input when the two widths happen to match.
  bool write_split_sponge_widths = false;
};

} // namespace lbm3d

#endif
