#ifndef LBM3D_SINGLE_LEVEL_DRIVER_H_
#define LBM3D_SINGLE_LEVEL_DRIVER_H_

#include "LBM3D.H"
#include "SolverParameters.H"
#include <PhysicsParameters.H>

#include <functional>
#include <memory>

namespace lbm3d {

namespace detail {
class RunControl;
} // namespace detail

// Owns one complete-domain solver run: initialization, stopping rules, and
// step progress. Partial fine levels belong to FixedHierarchyDriver.
class SingleLevelDriver {
public:
  SingleLevelDriver(SolverParameters parameters, PhysicsParameters physics,
                    CaseDefinition case_definition,
                    amrex::Geometry const& geometry, GridLayout grid_layout);
  ~SingleLevelDriver();

  // Run collectively once on all MPI ranks. after_init runs after InitData;
  // after_step runs after each completed step. Enable each callback on all
  // ranks or none. Complete matching MPI operations before returning or
  // throwing. A callback exception ends Run on every rank.
  // The optional correction must remain alive until Run returns.
  char const* Run(std::function<void(LBM3D const&)> const& after_step = {},
                  PopulationStepCorrection* correction = nullptr,
                  std::function<void(LBM3D const&)> const& after_init = {});
  LBM3D const& Solver() const { return m_solver; }

private:
  friend class detail::RunControl;
  LBM3D m_solver;
  std::unique_ptr<detail::RunControl> m_control;
};

} // namespace lbm3d

#endif
