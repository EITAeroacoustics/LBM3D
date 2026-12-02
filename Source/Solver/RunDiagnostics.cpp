#include "RunDiagnostics.H"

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
#if !LBM_ENABLE_TEST_HOOKS
  AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
      !m_timing && std::getenv("LBM_FIELD_FIFO") == nullptr,
      "Benchmark timing and LBM_FIELD_FIFO require LBM_ENABLE_TEST_HOOKS.");
#endif
}

void RunDiagnostics::AfterStep(LBM3D const& solver) {
#if LBM_ENABLE_TEST_HOOKS
  int const step = solver.Step();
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
    amrex::Print() << "LBM_BASELINE_TIMING steps=50 elapsed_max_s=" << elapsed
                   << " sec_per_step=" << elapsed / 50.0 << '\n';
  }
#endif
  if (m_metrics_interval > 0 &&
      (solver.Step() == 1 || solver.Step() % m_metrics_interval == 0)) {
    PrintStateMetrics(solver);
    m_last_metrics_step = solver.Step();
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

} // namespace lbm3d
