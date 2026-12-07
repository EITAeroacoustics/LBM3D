#include "Driver.H"

#include <utility>

using namespace amrex;

namespace lbm3d {

Driver::Driver(SolverParameters parameters, CaseDefinition case_definition,
               Geometry const& geometry, AmrInfo const& mesh_info,
               std::optional<GridLayout> grid_layout)
    : m_solver(parameters.nu, std::move(case_definition), geometry, mesh_info,
               std::move(grid_layout)),
      m_control(parameters) {}

void Driver::Run(std::function<void(LBM3D const&)> const& after_step,
                 PopulationStepCorrection* correction) {
  m_solver.InitData();
  m_control.Start();

  while (m_control.ShouldAdvance(m_solver)) {
    m_solver.AdvanceOneStep(correction);
    if (after_step) {
      after_step(m_solver);
    }

    if (m_control.FinishStep(m_solver)) {
      break;
    }
  }
}

} // namespace lbm3d
