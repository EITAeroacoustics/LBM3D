#ifndef LBM3D_RESOURCE_LOG_H_
#define LBM3D_RESOURCE_LOG_H_

#include <AMReX.H>
#include <AMReX_ParallelDescriptor.H>
#include <AMReX_ParmParse.H>
#include <AMReX_Print.H>
#ifdef AMREX_USE_CUDA
#include <AMReX_CArena.H>
#include <AMReX_Gpu.H>
#include <AMReX_BaseFab.H>
#endif
#include <sys/resource.h>
#include <sstream>

namespace lbm3d::input {

// Opt-in observations at existing phase boundaries. No barriers, resets
// of shared high-water marks, or device synchronizations for instrumentation.
class ResourceLog {
public:
  ResourceLog() {
    int enabled = 0;
    amrex::ParmParse("lbm3d").query("resource_usage", enabled);
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(enabled == 0 || enabled == 1,
                                     "log.resource_usage must be 0 or 1.");
    m_enabled = enabled != 0;
  }

  bool Enabled() const { return m_enabled; }
  double Start() const { return m_enabled ? amrex::second() : 0.; }

  void Report(char const* phase, double start, int step = -1,
              int level = -1) const {
    if (!m_enabled)
      return;
    double const elapsed = amrex::second() - start;
    std::ostringstream row;
    row << "LBM_RESOURCE phase=" << phase
        << " rank=" << amrex::ParallelDescriptor::MyProc()
        << " seconds=" << elapsed;
    if (step >= 0)
      row << " step=" << step;
    if (level >= 0)
      row << " level=" << level;
    rusage usage{};
    if (getrusage(RUSAGE_SELF, &usage) == 0) {
#ifdef __APPLE__
      row << " peak_rss_kib=" << usage.ru_maxrss / 1024;
#else
      row << " peak_rss_kib=" << usage.ru_maxrss;
#endif
    }
#ifdef AMREX_USE_CUDA
    std::size_t free_bytes = 0, total_bytes = 0;
    AMREX_GPU_SAFE_CALL(cudaMemGetInfo(&free_bytes, &total_bytes));
    row << " device_used_bytes=" << total_bytes - free_bytes
        << " peak_fab_bytes=" << amrex::TotalBytesAllocatedInFabsHWM();
    // AMReX may use other arena implementations. Missing is not zero.
    auto memory = [&](char const* label, amrex::Arena* arena) {
      if (auto const* pool = dynamic_cast<amrex::CArena const*>(arena))
        row << " " << label
            << "_live_bytes=" << pool->heap_space_actually_used() << " "
            << label << "_reserved_bytes=" << pool->heap_space_used();
    };
    memory("arena", amrex::The_Arena());
    memory("pinned", amrex::The_Pinned_Arena());
#endif
    amrex::AllPrint() << row.str() << '\n';
  }

private:
  bool m_enabled = false;
};
} // namespace lbm3d::input
#endif
