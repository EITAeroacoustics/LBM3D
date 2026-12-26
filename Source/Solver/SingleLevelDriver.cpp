#include "SingleLevelDriver.H"
#include "RunControl.H"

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
  return m_control->Run(m_solver, 1, m_solver, after_init, after_step,
                        [&] { m_solver.AdvanceOneStep(correction); });
}

} // namespace lbm3d
