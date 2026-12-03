#include "Driver.H"

#include <CoarseFineBoundary.H>

#include <AMReX_ParallelDescriptor.H>
#include <AMReX_Print.H>

#include <cmath>
#include <cstdint>
#include <limits>
#include <utility>

using namespace amrex;

namespace lbm3d {

namespace {

std::vector<BoxArray> AsBoxArrays(std::vector<Box> const& regions) {
  std::vector<BoxArray> arrays;
  arrays.reserve(regions.size());
  for (Box const& region : regions) {
    arrays.emplace_back(region);
  }
  return arrays;
}

} // namespace

namespace detail {

RunControl::RunControl(SolverParameters const& parameters)
    : m_max_step(parameters.max_step.value_or(std::numeric_limits<int>::max())),
      m_stop_time(
          parameters.stop_time.value_or(std::numeric_limits<Real>::max())),
      m_wall_time_limit_s(parameters.wall_time_limit_s),
      m_progress_interval(parameters.progress_interval) {
  AMREX_ALWAYS_ASSERT_WITH_MESSAGE(m_max_step >= 0,
                                   "max_step must be nonnegative.");
  AMREX_ALWAYS_ASSERT_WITH_MESSAGE(std::isfinite(m_stop_time) &&
                                       m_stop_time > Real(0.0),
                                   "stop_time must be finite and positive.");
  AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
      std::isfinite(m_wall_time_limit_s) && m_wall_time_limit_s >= Real(0.0),
      "lbm3d.wall_time_limit_s must be finite and nonnegative.");
  AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
      parameters.max_step || parameters.stop_time ||
          m_wall_time_limit_s > Real(0.0),
      "Set max_step, stop_time, or a positive lbm3d.wall_time_limit_s.");
  AMREX_ALWAYS_ASSERT_WITH_MESSAGE(m_progress_interval > 0,
                                   "lbm3d.progress_interval must be positive");

  Print() << "LBM_RUN_CONTROL max_step=" << m_max_step
          << " stop_time=" << m_stop_time
          << " wall_time_limit_s=" << m_wall_time_limit_s
          << " progress_interval=" << m_progress_interval << '\n';
}

void RunControl::Start() { m_wall_start = amrex::second(); }

bool RunControl::ShouldAdvance(LBM3D const& solver) const {
  return solver.Step() < m_max_step && solver.Time() < m_stop_time;
}

bool RunControl::FinishStep(LBM3D const& solver) const {
  int const step = solver.Step();
  bool const reached_stop_time = solver.Time() >= m_stop_time;
  Real elapsed = 0.0;
  bool reached_wall_limit = false;
  if (!reached_stop_time && m_wall_time_limit_s > 0.0) {
    elapsed = amrex::second() - m_wall_start;
    ParallelDescriptor::ReduceRealMax(elapsed);
    reached_wall_limit = elapsed >= m_wall_time_limit_s;
  }
  bool const report_progress = step == 1 || step % m_progress_interval == 0 ||
                               step == m_max_step || reached_stop_time ||
                               reached_wall_limit;
  if (report_progress) {
    Print() << "LBM STEP " << step << " ends."
            << " TIME = " << solver.Time() << " DT = " << solver.TimeStep()
            << '\n';
  }
  if (reached_wall_limit) {
    Print() << "LBM wall time limit reached after " << elapsed << " s at step "
            << step << '\n';
  }
  return reached_wall_limit;
}

} // namespace detail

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

RefinedDriver::RefinedDriver(SolverParameters parameters,
                             std::vector<CaseDefinition> definitions,
                             std::vector<Geometry> geometries,
                             AmrInfo const& mesh_info,
                             std::vector<GridLayout> layouts,
                             std::vector<BoxArray> covered_regions)
    : m_covered_regions(std::move(covered_regions)), m_control(parameters) {
  AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
      definitions.size() >= 2 && definitions.size() == geometries.size() &&
          definitions.size() == layouts.size() &&
          definitions.size() == m_covered_regions.size() + 1,
      "A refined run requires matching level definitions, geometry, layout "
      "and parent coverage for at least two levels.");
  AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
      definitions.size() <= 31, "Too many refined levels for int step counts.");
  std::int64_t const fine_steps_per_coarse = std::int64_t{1}
                                             << (definitions.size() - 1);
  m_max_safe_coarse_step =
      static_cast<int>(std::numeric_limits<int>::max() / fine_steps_per_coarse);
  AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
      !parameters.max_step || *parameters.max_step <= m_max_safe_coarse_step,
      "max_step would overflow the finest-level int step count.");
  m_levels.reserve(definitions.size());
  for (std::size_t level = 0; level < definitions.size(); ++level) {
    m_levels.push_back(std::make_unique<LBM3D>(
        parameters.nu, std::move(definitions[level]), geometries[level],
        mesh_info, std::move(layouts[level])));
  }
}

RefinedDriver::RefinedDriver(SolverParameters parameters,
                             std::vector<CaseDefinition> definitions,
                             std::vector<Geometry> geometries,
                             AmrInfo const& mesh_info,
                             std::vector<GridLayout> layouts,
                             std::vector<Box> covered_regions)
    : RefinedDriver(std::move(parameters), std::move(definitions),
                    std::move(geometries), mesh_info, std::move(layouts),
                    AsBoxArrays(covered_regions)) {}

RefinedDriver::~RefinedDriver() = default;

void RefinedDriver::Run(
    std::function<void(RefinedDriver const&)> const& after_step,
    PopulationStepCorrection* finest_correction,
    std::function<void(RefinedDriver const&)> const& after_init) {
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

void RefinedDriver::AdvanceLevel(int level,
                                 PopulationStepCorrection* finest_correction) {
  if (level + 1 == LevelCount()) {
    m_levels[level]->AdvanceOneStep(finest_correction);
    return;
  }
  auto& interface = *m_interfaces[level];
  interface.SaveCoarseOld();
  m_levels[level]->AdvanceOneStep();
  interface.SaveCoarseNew();
  AdvanceLevel(level + 1, finest_correction);
  interface.FillFineHalfStep();
  AdvanceLevel(level + 1, finest_correction);
  interface.FillFineFullStep();
  interface.RestrictFineToCoarse();
}

} // namespace lbm3d
