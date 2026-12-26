#include "FixedHierarchyDriver.H"
#include <FixedLevelClock.H>
#include <MpiProfile.H>
#include "RunControl.H"
#include "HierarchyStepProbe.H"

#include <CoarseFineInterface.H>
#include <CoarseFineStateAccess.H>
#include <LBM3D.H>

#include <AMReX.H>
#include <AMReX_MultiFab.H>

#include <utility>

using namespace amrex;

namespace lbm3d {

FixedHierarchyDriver::FixedHierarchyDriver(
    SolverParameters parameters, PhysicsParameters physics,
    std::vector<CaseDefinition> definitions, std::vector<Geometry> geometries,
    std::vector<GridLayout> layouts)
    : m_control(std::make_unique<detail::RunControl>(parameters)) {
  AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
      definitions.size() >= 2 && definitions.size() == geometries.size() &&
          definitions.size() == layouts.size(),
      "A refined run requires matching level definitions, geometry and "
      "layout for at least two levels.");
  AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
      !physics.planar_wall,
      "wall.model=spalding requires a single-level planar channel.");
  // Check the parent ranges before even the level-zero point count.
  for (std::size_t level = 1; level < geometries.size(); ++level) {
    CoarseFineInterface::ValidateGeometry(geometries[level - 1],
                                          geometries[level]);
  }
  // The hierarchy determines coverage independently of caller-supplied flags.
  layouts.front().covers_domain = true;
  LBM3D::LevelGrid const base(
      geometries.front(), layouts.front(),
      "FixedHierarchyDriver requires level 0 grid boxes covering the "
      "complete geometry domain; only refined levels may be partial.");
  for (auto const& definition : definitions) {
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
        &definition == &definitions.front() || !definition.sponge_strength,
        "Fixed refinement permits a sponge only on level 0.");
    auto const& force = definition.uniform_body_force;
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
        force.x == 0.0 && force.y == 0.0 && force.z == 0.0,
        "FixedHierarchyDriver requires zero uniform body force on every "
        "level; fixed coarse-fine transfer does not support forcing.");
  }
  m_covered_regions.reserve(layouts.size() - 1);
  m_shell_layouts.reserve(layouts.size() - 1);
  for (std::size_t level = 1; level < layouts.size(); ++level) {
    auto covered = layouts[level].boxes;
    covered.coarsen(2);
    m_shell_layouts.push_back(CoarseFineInterface::CheckCoverage(
        layouts[level - 1].boxes, layouts[level].boxes, covered));
    m_covered_regions.push_back(std::move(covered));
  }
  auto const sponge = definitions.front().sponge_strength;
  m_levels.reserve(definitions.size());
  m_levels.push_back(std::unique_ptr<LBM3D>(
      new LBM3D(parameters.nu, physics, std::move(definitions.front()), base)));
  for (std::size_t level = 1; level < definitions.size(); ++level) {
    layouts[level].covers_domain = false;
    m_levels.push_back(std::make_unique<LBM3D>(
        parameters.nu, physics, std::move(definitions[level]),
        geometries[level], std::move(layouts[level])));
  }
  for (std::size_t level = 1; level < m_levels.size(); ++level) {
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
        m_levels[level]->TimeStep() * 2.0 == m_levels[level - 1]->TimeStep(),
        "FixedHierarchyDriver requires a 2:1 time step between adjacent "
        "levels.");
  }
  // LBM3D has now checked the field layout and device access. Check dense
  // fields locally. InitData verifies field presence across all ranks.
  if (sponge && sponge->local_size() > 0) {
    auto const guard = amrex::grow(m_covered_regions.front().minimalBox(), 1);
    if (sponge->boxArray().intersects(guard))
      AMREX_ALWAYS_ASSERT_WITH_MESSAGE(sponge->max(guard, 0, 0, true) <= 0,
                                       "Active level-0 sponge must stay one "
                                       "cell outside the first refined patch.");
  }
}

FixedHierarchyDriver::~FixedHierarchyDriver() = default;

FixedHierarchyDriver::InterfaceStorage
FixedHierarchyDriver::InterfaceBytes(int parent) const {
  auto const& interface = *m_interfaces.at(parent);
  return {interface.FieldBytes(), interface.ExchangePinnedBytes(),
          interface.OddLinkCount(), interface.OddLinkBytes()};
}

std::size_t FixedHierarchyDriver::InterfaceDeviceBytes(int parent) const {
  return m_interfaces.at(parent)->ExchangeDeviceBytes();
}

std::size_t FixedHierarchyDriver::InterfacePlanDeviceBytes(int parent) const {
  return m_interfaces.at(parent)->PlanDeviceBytes();
}

char const* FixedHierarchyDriver::Run(
    std::function<void(FixedHierarchyDriver const&)> const& after_step,
    PopulationStepCorrection* finest_correction,
    std::function<void(FixedHierarchyDriver const&)> const& after_init) {
  // Level zero owns the staging buffers throughout initialization and Run.
  // Each InitData, including any restart halo fill, completes before growth.
  m_levels.front()->InitData();
  auto& workspace = detail::CoarseFineStateAccess::Workspace(*m_levels.front());
  for (std::size_t level = 1; level < m_levels.size(); ++level)
    detail::CoarseFineStateAccess::InitFineLevel(*m_levels[level], workspace);
  m_interfaces.reserve(m_covered_regions.size());
  for (std::size_t level = 0; level < m_covered_regions.size(); ++level) {
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
        m_levels[level + 1]->Step() ==
            detail::LevelStep(m_levels[level]->Step(), 1),
        "Restart level clocks are not synchronized.");
    m_interfaces.push_back(std::unique_ptr<CoarseFineInterface>(
        new CoarseFineInterface(*m_levels[level], *m_levels[level + 1],
                                m_covered_regions[level], &workspace,
                                m_shell_layouts[level])));
  }
  std::vector<detail::ShellLayout>().swap(m_shell_layouts);
  m_control->Prepare(m_levels.front()->Step(), LevelCount(),
                     m_levels.front()->TimeStep());
  if (after_init) {
    detail::CollectiveCallback(ParallelDescriptor::Communicator(), "after_init",
                               m_levels.front()->Step(),
                               [&] { after_init(*this); });
  }
  m_control->StartTimer();

  while (m_control->ShouldAdvance(*m_levels.front())) {
    AdvanceLevel(0, finest_correction);
    if (after_step) {
      m_control->ObserveStep(m_levels.front()->Step(),
                             [&] { after_step(*this); });
    }
    if (m_control->FinishStep(*m_levels.front())) {
      return "wall_time";
    }
  }
  return m_control->EndReason();
}

void FixedHierarchyDriver::AdvanceLevel(
    int level, PopulationStepCorrection* finest_correction) {
  profile::LevelScope const scope(level);
  if (level + 1 == LevelCount()) {
    m_levels[level]->AdvanceOneStep(finest_correction);
    return;
  }
  auto& interface = *m_interfaces[level];
  interface.BeginCoarseStep();
  m_levels[level]->AdvanceOneStep();
  interface.SaveCoarseNew();
  AdvanceLevel(level + 1, finest_correction);
  interface.FillFineHalfStep();
#if LBM_ENABLE_TEST_HOOKS
  if (test::hierarchy_step_probe)
    test::hierarchy_step_probe(level + 1, *m_levels[level + 1]);
#endif
  AdvanceLevel(level + 1, finest_correction);
  interface.FillFineFullStep();
#if LBM_ENABLE_TEST_HOOKS
  if (test::hierarchy_step_probe)
    test::hierarchy_step_probe(level + 1, *m_levels[level + 1]);
#endif
  interface.RestrictFineToCoarse();
}

} // namespace lbm3d
