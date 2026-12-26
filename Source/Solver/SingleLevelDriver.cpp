#include "SingleLevelDriver.H"
#include "RunControl.H"

#include <AMReX.H>

#include <utility>

using namespace amrex;

namespace lbm3d {

SingleLevelDriver::SingleLevelDriver(SolverParameters parameters,
                                     PhysicsParameters physics,
                                     CaseDefinition case_definition,
                                     Geometry const& geometry,
                                     GridLayout grid_layout)
    : m_solver(
          parameters.nu, physics, std::move(case_definition),
          LBM3D::LevelGrid(geometry, grid_layout,
                           "SingleLevelDriver requires grid boxes covering "
                           "the complete geometry domain; use "
                           "FixedHierarchyDriver for partial refined levels.")),
      m_control(std::make_unique<detail::RunControl>(parameters)) {}

SingleLevelDriver::~SingleLevelDriver() = default;

char const*
SingleLevelDriver::Run(std::function<void(LBM3D const&)> const& after_step,
                       PopulationStepCorrection* correction,
                       std::function<void(LBM3D const&)> const& after_init) {
  m_solver.InitData();
  m_control->Prepare(m_solver.Step(), 1, m_solver.TimeStep());
  if (after_init) {
    detail::CollectiveCallback(ParallelDescriptor::Communicator(), "after_init",
                               m_solver.Step(), [&] { after_init(m_solver); });
  }
  m_control->StartTimer();

  while (m_control->ShouldAdvance(m_solver)) {
    m_solver.AdvanceOneStep(correction);
    if (after_step) {
      m_control->ObserveStep(m_solver.Step(), [&] { after_step(m_solver); });
    }

    if (m_control->FinishStep(m_solver)) {
      return "wall_time";
    }
  }
  return m_control->EndReason();
}

} // namespace lbm3d
