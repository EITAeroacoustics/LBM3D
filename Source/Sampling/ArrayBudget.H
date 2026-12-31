#ifndef LBM3D_ARRAY_BUDGET_H_
#define LBM3D_ARRAY_BUDGET_H_

#include <ArrayCapacity.H>
#include <ArchiveCollectives.H>
#include <AMReX_ParallelDescriptor.H>
#include <AMReX_Print.H>
#include <algorithm>
#include <cstddef>
#include <limits>
#include <stdexcept>
#include <string>
#include <unistd.h>

namespace lbm3d::detail {

// Pinning cannot exceed physical RAM. Current system free memory is not
// a hard limit, and page-lock quotas differ across accelerator backends.
inline std::size_t PinnedByteLimit() {
#if defined(AMREX_USE_GPU) && defined(_SC_PHYS_PAGES)
  auto const pages = sysconf(_SC_PHYS_PAGES);
  auto const size = sysconf(_SC_PAGESIZE);
  if (pages > 0 && size > 0 &&
      std::size_t(pages) <= ArrayCapacity::limit / size)
    return std::size_t(pages) * size;
#endif
  return ArrayCapacity::limit;
}

// All ranks, including empty owners, agree before any optional reporting.
// A phase identifies a combined budget. Sampling reports omit the phase.
inline void CheckArrayBudget(ArrayCapacity const& bytes, bool report,
                             char const* phase = nullptr,
                             std::size_t device_limit = DeviceByteLimit(),
                             std::size_t pin_limit = PinnedByteLimit()) {
  namespace pd = amrex::ParallelDescriptor;
  auto const owner =
      case_io::FirstFailure(!FitsArrayBudget(bytes, device_limit, pin_limit));
  auto const physical = bytes.Physical();
  if (owner != pd::NProcs()) {
    // Explicit limits on a buffer role still diagnose that role on CPU.
    auto const& failed =
        physical.HostBytes() > ArrayCapacity::limit ? physical : bytes;
    auto const reason = "host_bytes=" + std::to_string(failed.HostBytes()) +
                        " pinned_bytes=" + std::to_string(failed.pinned) +
                        " pinned_limit=" + std::to_string(pin_limit) +
                        " device_bytes=" + std::to_string(failed.device) +
                        " device_limit=" + std::to_string(device_limit);
    throw std::runtime_error(
        (phase ? std::string("combined capacity exceeded phase=") + phase +
                     " rank="
               : std::string("sampling capacity exceeded rank=")) +
        std::to_string(owner) + " " + case_io::FailureMessage(owner, reason));
  }
  if (report) {
    amrex::Long local[]{amrex::Long(physical.HostBytes()),
                        amrex::Long(physical.pinned),
                        amrex::Long(physical.device)};
    amrex::Long peak[3];
    std::copy_n(local, 3, peak);
    pd::ReduceLongMax(peak, 3);
    int rank[3];
    for (int i = 0; i < 3; ++i)
      rank[i] = local[i] == peak[i] ? pd::MyProc() : pd::NProcs();
    pd::ReduceIntMin(rank, 3);
    // Rank counts are int. Summing the high and low 32-bit halves cannot
    // overflow Long even for synthetic layouts near the address limit.
    amrex::Long parts[6];
    for (int i = 0; i < 3; ++i) {
      parts[2 * i] = local[i] >> 32;
      parts[2 * i + 1] = local[i] & 0xffffffffLL;
    }
    pd::ReduceLongSum(parts, 6);
    auto total = [&](int i) -> amrex::Long {
      auto hi = parts[2 * i] + (parts[2 * i + 1] >> 32);
      return hi > (std::numeric_limits<amrex::Long>::max() >> 32)
                 ? -1
                 : (hi << 32) + (parts[2 * i + 1] & 0xffffffffLL);
    };
    amrex::Print() << (phase ? std::string("COMBINED_CAPACITY phase=") + phase
                             : std::string("SAMPLING_CAPACITY"))
                   << " host_bytes=" << peak[0] << " host_rank=" << rank[0]
                   << " pinned_subset_bytes=" << peak[1]
                   << " pinned_rank=" << rank[1] << " device_bytes=" << peak[2]
                   << " device_rank=" << rank[2]
                   << " job_host_bytes=" << total(0)
                   << " job_pinned_subset_bytes=" << total(1)
                   << " job_device_bytes=" << total(2)
                   << (phase ? " scope=known_arrays"
                             : " excludes=solver_AA,halo,optional_cache,"
                               "fab_padding,pool_reservation,runtime_overhead")
                   << '\n';
  }
}

} // namespace lbm3d::detail
#endif
