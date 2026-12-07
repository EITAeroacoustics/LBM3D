#include "FixedHierarchyDriver.H"

#include <CoarseFineBoundary.H>

#include <cstdint>
#include <limits>
#include <utility>

using namespace amrex;

namespace lbm3d {

FixedHierarchyDriver::FixedHierarchyDriver(
    SolverParameters parameters, std::vector<CaseDefinition> definitions,
    std::vector<Geometry> geometries, AmrInfo const& mesh_info,
    std::vector<GridLayout> layouts)
    : m_control(parameters) {
  AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
      definitions.size() >= 2 && definitions.size() == geometries.size() &&
          definitions.size() == layouts.size(),
      "A refined run requires matching level definitions, geometry and "
      "layout for at least two levels.");
  auto const& base_boxes = layouts.front().boxes;
  auto const& base_domain = geometries.front().Domain();
  AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
      !base_boxes.empty() && base_boxes.isDisjoint() &&
          base_boxes.minimalBox() == base_domain &&
          base_boxes.numPts() == base_domain.numPts(),
      "FixedHierarchyDriver requires level 0 grid boxes covering the "
      "complete geometry domain; only refined levels may be partial.");
  AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
      definitions.size() <= 31, "Too many refined levels for int step counts.");
  std::int64_t const fine_steps_per_coarse = std::int64_t{1}
                                             << (definitions.size() - 1);
  m_max_safe_coarse_step =
      static_cast<int>(std::numeric_limits<int>::max() / fine_steps_per_coarse);
  AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
      !parameters.max_step || *parameters.max_step <= m_max_safe_coarse_step,
      "max_step would overflow the finest-level int step count.");
  m_covered_regions.reserve(layouts.size() - 1);
  for (std::size_t level = 1; level < layouts.size(); ++level) {
    auto covered = layouts[level].boxes;
    covered.coarsen(2);
    m_covered_regions.push_back(std::move(covered));
  }
  m_levels.reserve(definitions.size());
  for (std::size_t level = 0; level < definitions.size(); ++level) {
    m_levels.push_back(std::make_unique<LBM3D>(
        parameters.nu, std::move(definitions[level]), geometries[level],
        mesh_info, std::move(layouts[level])));
  }
}

FixedHierarchyDriver::~FixedHierarchyDriver() = default;

void FixedHierarchyDriver::Run(
    std::function<void(FixedHierarchyDriver const&)> const& after_step,
    PopulationStepCorrection* finest_correction,
    std::function<void(FixedHierarchyDriver const&)> const& after_init) {
  for (auto& solver : m_levels) {
    solver->InitData();
  }
  m_interfaces.reserve(m_covered_regions.size());
  for (std::size_t level = 0; level < m_covered_regions.size(); ++level) {
    m_interfaces.push_back(std::make_unique<CoarseFineBoundary>(
        *m_levels[level], *m_levels[level + 1], m_covered_regions[level]));
  }
  if (after_init) {
    after_init(*this);
  }
  m_control.Start();

  while (m_control.ShouldAdvance(*m_levels.front())) {
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
        m_levels.front()->Step() < m_max_safe_coarse_step,
        "Refined run reached the finest-level int step-count limit.");
    AdvanceLevel(0, finest_correction);
    if (after_step) {
      after_step(*this);
    }
    if (m_control.FinishStep(*m_levels.front())) {
      break;
    }
  }
}

void FixedHierarchyDriver::AdvanceLevel(
    int level, PopulationStepCorrection* finest_correction) {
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
  AdvanceLevel(level + 1, finest_correction);
  interface.FillFineFullStep();
  interface.RestrictFineToCoarse();
}

} // namespace lbm3d
