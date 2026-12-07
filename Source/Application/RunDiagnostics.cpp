#include "RunDiagnostics.H"

#include "CompositeMetrics.H"
#include "CompositeMetricsPlan.H"
#include "CoveredCellPlan.H"
#include "SamplePlane.H"
#include "SamplePoints.H"
#include "SolverParameters.H"
#include "StateMetrics.H"
#include "StateSummary.H"

#if LBM_ENABLE_TEST_HOOKS
#include "StateStream.H"
#endif

#include <LBM3D.H>

#include <AMReX.H>
#include <AMReX_BoxArray.H>
#include <AMReX_Geometry.H>
#include <AMReX_Gpu.H>
#include <AMReX_ParallelDescriptor.H>
#include <AMReX_ParmParse.H>
#include <AMReX_Print.H>

#include <cstdlib>
#include <cmath>
#include <filesystem>
#include <iomanip>
#include <memory>
#include <ostream>
#include <string>
#include <system_error>

namespace lbm3d {

namespace {

int PlaneIndexAtPosition(amrex::Geometry const& geometry, int axis,
                         double position) {
  AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
      std::isfinite(position), "lbm3d.sample_plane_position must be finite.");
  auto const& domain = geometry.Domain();
  double const offset =
      (position - geometry.ProbLo(axis)) / geometry.CellSize(axis);
  AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
      offset >= 0.0 && offset < domain.length(axis),
      "lbm3d.sample_plane_position must lie inside the physical domain.");
  return domain.smallEnd(axis) + static_cast<int>(offset);
}

void ValidateCompositeLevels(
    std::vector<LBM3D const*> const& levels,
    std::vector<CoveredCellPlan const*> const& covered_plans) {
  for (std::size_t level = 0; level < levels.size(); ++level) {
    if (covered_plans[level] != nullptr) {
      ValidateFinalState(*levels[level], *covered_plans[level]);
    } else {
      ValidateFinalState(*levels[level]);
    }
  }
}

} // namespace

void ReduceAndPrintIbmLoad(int step, double time_step,
                           std::array<double, 3> const& local_force,
                           std::array<double, 3> const& local_torque) {
  double loads[6]{local_force[0],  local_force[1],  local_force[2],
                  local_torque[0], local_torque[1], local_torque[2]};
  amrex::ParallelDescriptor::ReduceRealSum(loads, 6);
  for (double& load : loads) {
    load /= time_step;
  }
  amrex::Print() << std::setprecision(17) << "LBM_IBM_LOAD step=" << step
                 << " force=" << loads[0] << ',' << loads[1] << ',' << loads[2]
                 << " torque=" << loads[3] << ',' << loads[4] << ',' << loads[5]
                 << '\n';
}

RunDiagnostics::RunDiagnostics(amrex::Geometry const& output_geometry) {
  amrex::ParmParse lbm_pp("lbm3d");
  lbm_pp.query("metrics_interval", m_metrics_interval);
  lbm_pp.query("field_summary", m_field_summary);
  lbm_pp.query("timing", m_timing);
  lbm_pp.query("sample_plane_path", m_sample_plane_path);
  lbm_pp.query("sample_plane_axis", m_sample_plane_axis);
  lbm_pp.query("sample_plane_index", m_sample_plane_index);
  double sample_plane_position = 0.0;
  m_has_sample_plane_position =
      lbm_pp.query("sample_plane_position", sample_plane_position);
  lbm_pp.query("sample_points_input", m_sample_points_input);
  lbm_pp.query("sample_points_output", m_sample_points_output);
  AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
      m_metrics_interval >= 0, "lbm3d.metrics_interval must be nonnegative.");
  AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
      m_sample_points_input.empty() == m_sample_points_output.empty(),
      "lbm3d.sample_points_input and sample_points_output must be set "
      "together.");
  AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
      !m_timing || m_metrics_interval == 0,
      "Pure-step lbm3d.timing requires lbm3d.metrics_interval=0.");
  if (!m_sample_plane_path.empty()) {
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
        m_sample_plane_axis >= 0 && m_sample_plane_axis < 3,
        "lbm3d.sample_plane_axis must be 0, 1, or 2.");
    if (m_has_sample_plane_position) {
      m_sample_plane_index = PlaneIndexAtPosition(
          output_geometry, m_sample_plane_axis, sample_plane_position);
    } else {
      auto const& domain = output_geometry.Domain();
      AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
          m_sample_plane_index >= domain.smallEnd(m_sample_plane_axis) &&
              m_sample_plane_index <= domain.bigEnd(m_sample_plane_axis),
          "lbm3d.sample_plane_index lies outside the domain.");
    }
  }
#if !LBM_ENABLE_TEST_HOOKS
  AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
      !m_timing && std::getenv("LBM_FIELD_FIFO") == nullptr,
      "Benchmark timing and LBM_FIELD_FIFO require LBM_ENABLE_TEST_HOOKS.");
#endif
  if (!m_sample_points_input.empty()) {
    if (amrex::ParallelDescriptor::IOProcessor()) {
      std::error_code path_error;
      AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
          !std::filesystem::equivalent(m_sample_points_input,
                                       m_sample_points_output, path_error),
          "Sample point input and output refer to the same file: " +
              m_sample_points_input +
              "; choose a different lbm3d.sample_points_output.");
    }
    ValidateSamplePointsInput(m_sample_points_input, output_geometry);
  }
}

RunDiagnostics::~RunDiagnostics() = default;

void RunDiagnostics::EnsureCompositePlans(
    std::vector<LBM3D const*> const& levels,
    std::vector<amrex::BoxArray> const& covered_regions) {
  if (!m_covered_plan_views.empty()) {
    return;
  }
  AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
      levels.size() >= 2 && levels.size() == covered_regions.size() + 1,
      "Composite diagnostics require one covered region per parent level.");
  m_covered_plans.reserve(covered_regions.size());
  m_covered_plan_views.reserve(levels.size());
  for (std::size_t level = 0; level < covered_regions.size(); ++level) {
    m_covered_plans.push_back(std::make_unique<CoveredCellPlan>(
        levels[level]->DistributionState(), covered_regions[level]));
    m_covered_plan_views.push_back(m_covered_plans.back().get());
  }
  m_covered_plan_views.push_back(nullptr);
}

void RunDiagnostics::ValidateTimingRun(SolverParameters const& parameters,
                                       int ibm_load_interval) const {
  if (!m_timing) {
    return;
  }
  AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
      parameters.wall_time_limit_s == 0.0,
      "Pure-step timing requires lbm3d.wall_time_limit_s=0.");
  AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
      parameters.progress_interval >= timing_end_step,
      "Pure-step timing requires lbm3d.progress_interval>=60.");
  AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
      ibm_load_interval == 0 || ibm_load_interval > timing_end_step,
      "Pure-step timing requires ibm.load_interval=0 or greater than 60.");
}

void RunDiagnostics::RecordTiming(int step, bool refined) {
#if LBM_ENABLE_TEST_HOOKS
  if (m_timing && step == timing_warmup_steps) {
    amrex::Gpu::streamSynchronizeAll();
    amrex::ParallelDescriptor::Barrier();
    amrex::Print() << "LBM_TIMING_START step=" << timing_warmup_steps
                   << std::endl;
    amrex::ParallelDescriptor::Barrier();
    m_measured_start = amrex::second();
  } else if (m_timing && step == timing_end_step) {
    amrex::Gpu::streamSynchronizeAll();
    double elapsed = amrex::second() - m_measured_start;
    amrex::ParallelDescriptor::ReduceRealMax(elapsed);
    amrex::Print() << (refined ? "LBM_REFINED_TIMING" : "LBM_BASELINE_TIMING")
                   << " steps=" << timing_measured_steps
                   << " elapsed_max_s=" << elapsed
                   << " sec_per_step=" << elapsed / timing_measured_steps
                   << '\n';
    m_timing_completed = true;
  }
#else
  (void)step;
  (void)refined;
#endif
}

void RunDiagnostics::RequireCompletedTiming(int step) const {
  AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
      !m_timing || m_timing_completed,
      "lbm3d.timing requires 10 warmup and 50 measured steps; run ended at "
      "step " +
          std::to_string(step) + ". Increase max_step or stop_time.");
}

void RunDiagnostics::AfterStep(LBM3D const& solver) {
  RecordTiming(solver.Step(), false);
  if (m_metrics_interval > 0 &&
      (solver.Step() == 1 || solver.Step() % m_metrics_interval == 0)) {
    PrintStateMetrics(solver);
    m_last_metrics_step = solver.Step();
  }
}

void RunDiagnostics::ValidateRefinedOptions() const {
  AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
      !m_field_summary && std::getenv("LBM_FIELD_FIFO") == nullptr,
      "Refined runs do not support field summaries or FIFO field streams.");
  AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
      m_sample_plane_path.empty() || m_has_sample_plane_position,
      "Refined sample planes require lbm3d.sample_plane_position.");
}

std::optional<double>
RunDiagnostics::AfterStep(std::vector<LBM3D const*> const& levels,
                          std::vector<amrex::BoxArray> const& covered_regions) {
  int const step = levels.front()->Step();
  RecordTiming(step, true);
  if (m_metrics_interval > 0 && (step == 1 || step % m_metrics_interval == 0)) {
    EnsureCompositePlans(levels, covered_regions);
    ValidateCompositeLevels(levels, m_covered_plan_views);
    return PrintCompositeMetrics(levels, covered_regions);
  }
  return std::nullopt;
}

void RunDiagnostics::Finish(LBM3D const& solver) {
  if (m_metrics_interval == 0) {
    ValidateFinalState(solver);
  } else if (solver.Step() != m_last_metrics_step) {
    PrintStateMetrics(solver);
  }
  RequireCompletedTiming(solver.Step());
  if (m_field_summary) {
    PrintStateSummary(solver);
  }
  if (!m_sample_plane_path.empty()) {
    WriteSamplePlane(solver, m_sample_plane_axis, m_sample_plane_index,
                     m_sample_plane_path);
  }
  if (!m_sample_points_input.empty()) {
    WriteSamplePoints({&solver}, m_sample_points_input, m_sample_points_output);
  }
#if LBM_ENABLE_TEST_HOOKS
  if (std::getenv("LBM_FIELD_FIFO") != nullptr) {
    StreamStateToFifo(solver);
  }
#endif
}

double
RunDiagnostics::Finish(std::vector<LBM3D const*> const& levels,
                       std::vector<amrex::BoxArray> const& covered_regions) {
  if (levels.front()->Step() != m_last_metrics_step) {
    EnsureCompositePlans(levels, covered_regions);
    ValidateCompositeLevels(levels, m_covered_plan_views);
    PrintCompositeMetrics(levels, covered_regions);
  }
  RequireCompletedTiming(levels.front()->Step());
  if (!m_sample_plane_path.empty()) {
    WriteSamplePlane(levels, covered_regions, m_sample_plane_axis,
                     m_sample_plane_index, m_sample_plane_path);
  }
  if (!m_sample_points_input.empty()) {
    WriteSamplePoints(levels, m_sample_points_input, m_sample_points_output);
  }
  return *m_last_composite_mass;
}

double RunDiagnostics::PrintCompositeMetrics(
    std::vector<LBM3D const*> const& levels,
    std::vector<amrex::BoxArray> const& covered_regions) {
  EnsureCompositePlans(levels, covered_regions);
  auto const moments =
      detail::ComputeCompositeMoments(levels, m_covered_plan_views);
  int const step = levels.front()->Step();
  m_last_composite_mass = moments.mass;
  amrex::Print() << std::setprecision(17)
                 << "LBM_COMPOSITE_METRICS step=" << step
                 << " levels=" << levels.size() << " mass=" << moments.mass
                 << " momentum=" << moments.momentum[0] << ','
                 << moments.momentum[1] << ',' << moments.momentum[2]
                 << " kinetic=" << moments.kinetic_energy << '\n';
  m_last_metrics_step = step;
  return moments.mass;
}

} // namespace lbm3d
