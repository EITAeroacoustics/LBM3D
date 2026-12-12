#include "RunDiagnostics.H"

#include "ProbeSeries.H"
#include "SamplePlane.H"
#include "SamplePoints.H"
#include "StateMetrics.H"
#include "StateSummary.H"

#if LBM_ENABLE_TEST_HOOKS
#include "StateStream.H"
#endif

#include <CompositeMetrics.H>
#include <FixedHierarchyDriver.H>
#include <LBM3D.H>

#include <AMReX.H>
#include <AMReX_Gpu.H>
#include <AMReX_ParallelDescriptor.H>
#include <AMReX_Print.H>

#include <cstdlib>
#include <iomanip>
#include <memory>
#include <ostream>
#include <string>
#include <utility>
#include <vector>

namespace lbm3d {

namespace {

std::vector<LBM3D const*>
HierarchyLevels(FixedHierarchyDriver const& hierarchy) {
  std::vector<LBM3D const*> levels;
  levels.reserve(hierarchy.LevelCount());
  for (int level = 0; level < hierarchy.LevelCount(); ++level) {
    levels.push_back(&hierarchy.Level(level));
  }
  return levels;
}

} // namespace

RunDiagnostics::RunDiagnostics(amrex::Geometry const& output_geometry) {
  LoadInput(output_geometry);
}

RunDiagnostics::~RunDiagnostics() = default;

void RunDiagnostics::ConfigureProbeSeries(std::vector<LBM3D const*> levels,
                                          bool protect_probe_files) {
  for (auto const& group : m_probe_groups) {
    m_probe_series.push_back(std::make_unique<ProbeSeries>(
        levels, group.input, group.output, group.interval_steps, group.fields,
        protect_probe_files));
  }
}

void RunDiagnostics::EnsureCompositeSampler(
    FixedHierarchyDriver const& hierarchy) {
  if (m_composite_sampler) {
    return;
  }
  m_composite_sampler = std::make_unique<CompositeStateSampler>(hierarchy);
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
    amrex::Print() << (refined ? "LBM_REFINED_TIMING"
                               : "LBM_SINGLE_LEVEL_TIMING")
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
      "lbm3d.timing requires " + std::to_string(timing_warmup_steps) +
          " warmup and " + std::to_string(timing_measured_steps) +
          " measured steps; run ended at step " + std::to_string(step) +
          ". Increase max_step or stop_time.");
}

void RunDiagnostics::AfterStep(LBM3D const& solver) {
  RecordTiming(solver.Step(), false);
  for (auto& group : m_probe_series) {
    group->RecordCoarseStep(solver.Step());
  }
  if (m_metrics_interval > 0 &&
      (solver.Step() == 1 || solver.Step() % m_metrics_interval == 0)) {
    PrintStateMetrics(solver);
    m_last_metrics_step = solver.Step();
  }
}

std::optional<double>
RunDiagnostics::AfterStep(FixedHierarchyDriver const& hierarchy) {
  int const step = hierarchy.Level(0).Step();
  RecordTiming(step, true);
  for (auto& group : m_probe_series) {
    group->RecordCoarseStep(step);
  }
  if (m_metrics_interval > 0 && (step == 1 || step % m_metrics_interval == 0)) {
    EnsureCompositeSampler(hierarchy);
    ValidateCompositeState(*m_composite_sampler);
    return PrintCompositeMetrics(hierarchy);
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
  for (auto const& request : m_sample_planes) {
    if (!request.path.empty()) {
      WriteSamplePlane(solver, request.axis, request.index, request.path);
    }
  }
  if (!m_sample_points_input.empty()) {
    WriteSamplePoints({&solver}, m_sample_points_input, m_sample_points_output);
  }
#if LBM_ENABLE_TEST_HOOKS
  if (std::getenv("LBM_FIELD_FIFO") != nullptr) {
    StreamStateToFifo(solver);
  }
#endif
  for (auto& group : m_probe_series) {
    group->Finish();
  }
  m_probe_series.clear();
}

double RunDiagnostics::Finish(FixedHierarchyDriver const& hierarchy) {
  int const step = hierarchy.Level(0).Step();
  if (step != m_last_metrics_step) {
    EnsureCompositeSampler(hierarchy);
    ValidateCompositeState(*m_composite_sampler);
    PrintCompositeMetrics(hierarchy);
  }
  RequireCompletedTiming(step);
  auto const levels = HierarchyLevels(hierarchy);
  for (auto const& request : m_sample_planes) {
    if (!request.path.empty()) {
      WriteSamplePlane(levels, hierarchy.CoveredRegions(), request.axis,
                       request.index, request.path);
    }
  }
  if (!m_sample_points_input.empty()) {
    WriteSamplePoints(levels, m_sample_points_input, m_sample_points_output);
  }
  for (auto& group : m_probe_series) {
    group->Finish();
  }
  m_probe_series.clear();
  return m_last_composite_mass;
}

double
RunDiagnostics::PrintCompositeMetrics(FixedHierarchyDriver const& hierarchy) {
  auto const moments = m_composite_sampler->Moments();
  int const step = hierarchy.Level(0).Step();
  m_last_composite_mass = moments.mass;
  amrex::Print() << std::setprecision(17)
                 << "LBM_COMPOSITE_METRICS step=" << step
                 << " levels=" << hierarchy.LevelCount()
                 << " mass=" << moments.mass
                 << " momentum=" << moments.momentum[0] << ','
                 << moments.momentum[1] << ',' << moments.momentum[2]
                 << " kinetic=" << moments.kinetic_energy << '\n';
  m_last_metrics_step = step;
  return moments.mass;
}

} // namespace lbm3d
