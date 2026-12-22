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
#include <algorithm>
#include <iomanip>
#include <string>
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

  // Only reset our own boundary samples. RSS and FAB watermarks remain
  // process-wide, including allocations released between observations.
  void BeginRun() {
#ifdef AMREX_USE_CUDA
    m_running = true;
    m_peak = {};
#endif
  }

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
    // Scheduler binding can make every process see device zero. The UUID
    // identifies the shared device. Its usage includes all processes.
    if (m_gpu_uuid.empty()) {
      cudaDeviceProp properties{};
      AMREX_GPU_SAFE_CALL(
          cudaGetDeviceProperties(&properties, amrex::Gpu::Device::deviceId()));
      std::ostringstream uuid;
      uuid << std::hex << std::setfill('0');
      for (unsigned char byte : properties.uuid.bytes)
        uuid << std::setw(2) << static_cast<unsigned>(byte);
      m_gpu_uuid = uuid.str();
    }
    std::size_t free_bytes = 0, total_bytes = 0;
    AMREX_GPU_SAFE_CALL(cudaMemGetInfo(&free_bytes, &total_bytes));
    auto const used = total_bytes - free_bytes;
    m_peak.device = std::max(m_peak.device, used);
    row << " device_used_bytes=" << used
        << " peak_fab_bytes=" << amrex::TotalBytesAllocatedInFabsHWM()
        << " gpu_uuid=" << m_gpu_uuid << " device_total_bytes=" << total_bytes
        << " window=" << (m_running ? "run" : "init")
        << " sampled_peak_device_used_bytes=" << m_peak.device;
    // AMReX may use other arena implementations. Missing is not zero.
    auto memory = [&](char const* label, amrex::Arena* arena, PoolPeak& peak) {
      if (auto const* pool = dynamic_cast<amrex::CArena const*>(arena)) {
        std::size_t const live = pool->heap_space_actually_used();
        std::size_t const reserved = pool->heap_space_used();
        peak.live = std::max(peak.live, live);
        peak.reserved = std::max(peak.reserved, reserved);
        row << " " << label << "_live_bytes=" << live << " " << label
            << "_reserved_bytes=" << reserved << " sampled_peak_" << label
            << "_live_bytes=" << peak.live << " sampled_peak_" << label
            << "_reserved_bytes=" << peak.reserved;
      }
    };
    memory("arena", amrex::The_Arena(), m_peak.arena);
    memory("pinned", amrex::The_Pinned_Arena(), m_peak.pinned);
#endif
    amrex::AllPrint() << row.str() << '\n';
  }

private:
  bool m_enabled = false;
#ifdef AMREX_USE_CUDA
  struct PoolPeak {
    std::size_t live = 0, reserved = 0;
  };
  struct WindowPeak {
    std::size_t device = 0;
    PoolPeak arena, pinned;
  };
  bool m_running = false;
  mutable WindowPeak m_peak;
  mutable std::string m_gpu_uuid;
#endif
};
} // namespace lbm3d::input
#endif
