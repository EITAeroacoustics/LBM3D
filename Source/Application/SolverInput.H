#ifndef LBM3D_SOLVER_INPUT_H_
#define LBM3D_SOLVER_INPUT_H_

#include "ModelOptions.H"
#include "SolverParameters.H"

namespace lbm3d {

// Input adapter for applications using AMReX ParmParse.
inline PhysicsParameters MakePhysicsParameters(ModelOptions const& model) {
  PhysicsParameters physics{};
  physics.relaxation = {model.smagorinsky_cs.value_or(0),
                        model.filter_width_ratio};
  if (model.wall == WallModel::Spalding)
    physics.planar_wall =
        PlanarWallParameters{model.spalding_layer, model.law, model.reflection};
  return physics;
}
struct SolverInput {
  SolverParameters parameters;
  ModelOptions model;
  ModelOptions const& Model() const { return model; }
};
SolverInput ReadSolverInput();

} // namespace lbm3d

#endif
