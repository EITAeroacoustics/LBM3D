#include "RunDiagnostics.H"

#include "CompositeMetrics.H"
#include "SamplePlane.H"
#include "StateMetrics.H"
#include "StateSummary.H"

#if LBM_ENABLE_TEST_HOOKS
#include "StateStream.H"
#endif

#include <LBM3D.H>

#include <AMReX.H>
#include <AMReX_Gpu.H>
#include <AMReX_ParallelDescriptor.H>
#include <AMReX_ParmParse.H>
#include <AMReX_Print.H>

#include <cstdlib>
#include <iomanip>
#include <ostream>

namespace lbm3d {

RunDiagnostics::RunDiagnostics() {
  amrex::ParmParse lbm_pp("lbm3d");
  lbm_pp.query("metrics_interval", m_metrics_interval);
  lbm_pp.query("field_summary", m_field_summary);
  lbm_pp.query("timing", m_timing);
  lbm_pp.query("sample_plane_path", m_sample_plane_path);
  lbm_pp.query("sample_plane_axis", m_sample_plane_axis);
  lbm_pp.query("sample_plane_index", m_sample_plane_index);
  AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
      m_metrics_interval >= 0, "lbm3d.metrics_interval must be nonnegative.");
  AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
      !m_timing || m_metrics_interval == 0,
      "Pure-step lbm3d.timing requires lbm3d.metrics_interval=0.");
#if !LBM_ENABLE_TEST_HOOKS
  AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
      !m_timing && std::getenv("LBM_FIELD_FIFO") == nullptr,
      "Benchmark timing and LBM_FIELD_FIFO require LBM_ENABLE_TEST_HOOKS.");
#endif
}

void RunDiagnostics::RecordTiming(int step, bool refined) {
#if LBM_ENABLE_TEST_HOOKS
  if (m_timing && step == 10) {
    amrex::Gpu::streamSynchronizeAll();
    amrex::ParallelDescriptor::Barrier();
    amrex::Print() << "LBM_TIMING_START step=10" << std::endl;
    amrex::ParallelDescriptor::Barrier();
    m_measured_start = amrex::second();
  } else if (m_timing && step == 60) {
    amrex::Gpu::streamSynchronizeAll();
    double elapsed = amrex::second() - m_measured_start;
    amrex::ParallelDescriptor::ReduceRealMax(elapsed);
    amrex::Print() << (refined ? "LBM_REFINED_TIMING" : "LBM_BASELINE_TIMING")
                   << " steps=50 elapsed_max_s=" << elapsed
                   << " sec_per_step=" << elapsed / 50.0 << '\n';
  }
#else
  (void)step;
  (void)refined;
#endif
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
      !m_field_summary && m_sample_plane_path.empty() &&
          std::getenv("LBM_FIELD_FIFO") == nullptr,
      "Refined runs currently support composite metrics and timing, but not "
      "field summaries, plane samples or FIFO field streams.");
}

void RunDiagnostics::AfterStep(std::vector<LBM3D const*> const& levels,
                               std::vector<amrex::Box> const& covered_regions) {
  int const step = levels.front()->Step();
  RecordTiming(step, true);
  if (m_metrics_interval > 0 && (step == 1 || step % m_metrics_interval == 0)) {
    for (std::size_t level = 0; level < levels.size(); ++level) {
      amrex::Box const* excluded =
          level < covered_regions.size() ? &covered_regions[level] : nullptr;
      ValidateFinalState(*levels[level], excluded, true);
    }
    PrintCompositeMetrics(levels, covered_regions);
  }
}

void RunDiagnostics::Finish(LBM3D const& solver) {
  if (m_metrics_interval == 0) {
    ValidateFinalState(solver);
  } else if (solver.Step() != m_last_metrics_step) {
    PrintStateMetrics(solver);
  }
  if (m_field_summary) {
    PrintStateSummary(solver);
  }
  if (!m_sample_plane_path.empty()) {
    WriteSamplePlane(solver, m_sample_plane_axis, m_sample_plane_index,
                     m_sample_plane_path);
  }
#if LBM_ENABLE_TEST_HOOKS
  if (std::getenv("LBM_FIELD_FIFO") != nullptr) {
    StreamStateToFifo(solver);
  }
#endif
}

void RunDiagnostics::Finish(std::vector<LBM3D const*> const& levels,
                            std::vector<amrex::Box> const& covered_regions) {
  for (std::size_t level = 0; level < levels.size(); ++level) {
    amrex::Box const* excluded =
        level < covered_regions.size() ? &covered_regions[level] : nullptr;
    ValidateFinalState(*levels[level], excluded, true);
  }
  if (levels.front()->Step() != m_last_metrics_step) {
    PrintCompositeMetrics(levels, covered_regions);
  }
}

void RunDiagnostics::PrintCompositeMetrics(
    std::vector<LBM3D const*> const& levels,
    std::vector<amrex::Box> const& covered_regions) {
  auto const moments = ComputeCompositeMoments(levels, covered_regions);
  int const step = levels.front()->Step();
  amrex::Print() << std::setprecision(17)
                 << "LBM_COMPOSITE_METRICS step=" << step
                 << " levels=" << levels.size() << " mass=" << moments.mass
                 << " momentum=" << moments.momentum[0] << ','
                 << moments.momentum[1] << ',' << moments.momentum[2]
                 << " kinetic=" << moments.kinetic_energy << '\n';
  m_last_metrics_step = step;
}

} // namespace lbm3d
