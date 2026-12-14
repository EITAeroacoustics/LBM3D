#include "RunDiagnostics.H"
#include "ScientificOutput.H"
#include "OutputMask.H"

#include "ProbeSeries.H"
#include "SamplePlane.H"
#include "SamplePoints.H"
#include "SamplePointPlan.H"
#include "StateMetrics.H"
#include "StateSummary.H"

#if LBM_ENABLE_TEST_HOOKS
#include "StateStream.H"
#include <MpiProfile.H>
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
#include <sstream>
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
#if LBM_ENABLE_TEST_HOOKS
  if (m_timing)
    profile::ReportDevice();
#endif
}

RunDiagnostics::~RunDiagnostics() = default;

void RunDiagnostics::ValidateProbeInputs(
    std::vector<sample_point_detail::PointLevel> const& levels) {
  for (auto const& group : m_probe_groups)
    sample_point_detail::ReadProbeGroup(group.input, group.name, levels,
                                        m_mask);
}

void RunDiagnostics::ConfigureProbeSeries(std::vector<LBM3D const*> levels,
                                          bool protect_probe_files) {
  if (m_probe_groups.empty())
    return;
  auto const grid = sample_point_detail::PointLevels(levels);
  // Reject any invalid group before reserving the first .partial file.
  std::vector<sample_point_detail::DistributedPoints> plans;
  plans.reserve(m_probe_groups.size());
  for (auto const& group : m_probe_groups)
    plans.push_back(sample_point_detail::ReadProbeGroup(group.input, group.name,
                                                        grid, m_mask));
  for (std::size_t i = 0; i < plans.size(); ++i) {
    auto const& group = m_probe_groups[i];
    m_probe_series.push_back(std::make_unique<ProbeSeries>(
        levels, std::move(plans[i]), group.output, group.interval_steps,
        group.fields, group.legacy_output, protect_probe_files));
  }
}

void RunDiagnostics::EnsureCompositeSampler(
    FixedHierarchyDriver const& hierarchy) {
  if (m_composite_sampler) {
    return;
  }
  m_composite_sampler = std::make_unique<CompositeStateSampler>(hierarchy);
}

void RunDiagnostics::RecordTiming(int step, int levels) {
#if LBM_ENABLE_TEST_HOOKS
  if (m_timing && step == timing_warmup_steps) {
    amrex::Gpu::streamSynchronizeAll();
    if (m_mpi_profile)
      profile::Begin(levels);
    amrex::ParallelDescriptor::Barrier();
    amrex::Print() << "LBM_TIMING_START step=" << timing_warmup_steps
                   << std::endl;
    amrex::ParallelDescriptor::Barrier();
    m_measured_start = amrex::second();
  } else if (m_timing && step == timing_end_step) {
    amrex::Gpu::streamSynchronizeAll();
    double elapsed = amrex::second() - m_measured_start;
    double const local_elapsed = elapsed;
    amrex::ParallelDescriptor::ReduceRealMax(elapsed);
    if (m_mpi_profile)
      profile::Finish(local_elapsed);
    amrex::Print() << (levels > 1 ? "LBM_REFINED_TIMING"
                                  : "LBM_SINGLE_LEVEL_TIMING")
                   << " steps=" << timing_measured_steps
                   << " elapsed_max_s=" << elapsed
                   << " sec_per_step=" << elapsed / timing_measured_steps
                   << '\n';
    m_timing_completed = true;
  }
#else
  (void)step;
  (void)levels;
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
  RecordTiming(solver.Step(), 1);
  ProbeSeries::RecordCoarseStep(m_probe_series, solver.Step());
  if (m_metrics_interval > 0 &&
      (solver.Step() == 1 || solver.Step() % m_metrics_interval == 0)) {
    PrintStateMetrics(solver);
    m_last_metrics_step = solver.Step();
  }
}

std::optional<double>
RunDiagnostics::AfterStep(FixedHierarchyDriver const& hierarchy) {
  int const step = hierarchy.Level(0).Step();
  RecordTiming(step, hierarchy.LevelCount());
  ProbeSeries::RecordCoarseStep(m_probe_series, step);
  if (m_metrics_interval > 0 && (step == 1 || step % m_metrics_interval == 0)) {
    EnsureCompositeSampler(hierarchy);
    ValidateCompositeState(*m_composite_sampler);
    return PrintCompositeMetrics(hierarchy);
  }
  return std::nullopt;
}

int RunDiagnostics::WriteFrame(std::vector<LBM3D const*> const& levels,
                               std::vector<amrex::BoxArray> const& covered) {
  int step = levels.front()->Step();
  AMREX_ALWAYS_ASSERT(SeriesEnabled() && step > m_last_frame);
  if (m_first_frame < 0)
    m_first_frame = step;
  auto& mask = m_mask;
  for (auto const& request : m_sample_planes)
    if (IsScientificOutput(request.path))
      WriteNativePlane(levels, covered, request.axis, request.index,
                       request.path, &mask, m_first_frame);
  if (!m_volume_path.empty())
    WriteVolumeXdmf(m_volume_path, levels, covered, mask, m_volume_plan,
                    m_first_frame);
  m_last_frame = step;
  amrex::Print() << "LBM_SERIES coarse_step=" << step
                 << " time=" << levels.front()->Time() << '\n';
  return m_first_frame;
}

std::string RunDiagnostics::FlushProbesForCheckpoint() {
  if (m_probe_series.empty())
    return {};
  std::ostringstream index;
  index << "LBM3D_PROBES_V1 group interval_steps last_step bytes output_file\n";
  for (std::size_t i = 0; i < m_probe_series.size(); ++i)
    m_probe_series[i]->FlushCheckpoint(index, m_probe_groups[i].name);
  return index.str();
}

void RunDiagnostics::PublishFrames() const {
  if (!SeriesEnabled())
    return;
  AMREX_ALWAYS_ASSERT(m_last_frame >= 0);
  for (auto const& request : m_sample_planes)
    if (IsScientificOutput(request.path))
      PublishSeries(request.path);
  if (!m_volume_path.empty())
    PublishSeries(m_volume_path);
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
    if (!request.path.empty() &&
        !(SeriesEnabled() && IsScientificOutput(request.path))) {
      WriteSamplePlane(solver, request.axis, request.index, request.path);
    }
  }
  if (!SeriesEnabled() && !m_volume_path.empty()) {
    auto& mask = m_mask;
    WriteVolumeXdmf(m_volume_path, {&solver}, {}, mask, m_volume_plan);
  }
  if (!m_sample_points_input.empty()) {
    WriteSamplePoints({&solver}, m_sample_points_input, m_sample_points_output,
                      m_mask);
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
  auto& mask = m_mask;
  for (auto const& request : m_sample_planes) {
    if (IsScientificOutput(request.path)) {
      if (SeriesEnabled())
        continue;
      WriteNativePlane(levels, hierarchy.CoveredRegions(), request.axis,
                       request.index, request.path, &mask);
    } else if (!request.path.empty()) {
      WriteSamplePlane(levels, hierarchy.CoveredRegions(), request.axis,
                       request.index, request.path);
    }
  }
  if (!SeriesEnabled() && !m_volume_path.empty())
    WriteVolumeXdmf(m_volume_path, levels, hierarchy.CoveredRegions(), mask,
                    m_volume_plan);
  if (!m_sample_points_input.empty()) {
    WriteSamplePoints(levels, m_sample_points_input, m_sample_points_output,
                      m_mask);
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
