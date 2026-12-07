#ifndef LBM3D_DRIVER_H_
#define LBM3D_DRIVER_H_

#include "LBM3D.H"
#include "SolverParameters.H"

#include <functional>
#include <memory>

namespace lbm3d {

namespace detail {
class RunControl;
} // namespace detail

// Owns one complete-domain solver run: initialization, stopping rules, and
// step progress. Partial fine levels belong to FixedHierarchyDriver.
class Driver {
public:
  Driver(SolverParameters parameters, CaseDefinition case_definition,
         amrex::Geometry const& geometry, GridLayout grid_layout);
  ~Driver();

  // Run collectively once on all MPI ranks. after_step runs on every rank;
  // callbacks must enter MPI collectives in the same order on every rank.
  // The optional correction must remain alive until Run returns.
  void Run(std::function<void(LBM3D const&)> const& after_step = {},
           PopulationStepCorrection* correction = nullptr);
  LBM3D const& Solver() const { return m_solver; }

private:
  LBM3D m_solver;
  std::unique_ptr<detail::RunControl> m_control;
};

} // namespace lbm3d

#endif
