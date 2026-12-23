#ifndef LBM3D_SAMPLE_STORAGE_H_
#define LBM3D_SAMPLE_STORAGE_H_

#include <AMReX_ParallelDescriptor.H>
#include <AMReX_Print.H>
#include <cstddef>

namespace lbm3d {

// Retained array capacity after binding or the first successful frame.
// Only the owner counts a shared buffer. No device reads or collectives.
template <class... Arrays> std::size_t CapacityBytes(Arrays const&... arrays) {
  return ((arrays.capacity() * sizeof(*arrays.data())) + ...);
}

struct SampleStorage {
  std::size_t host = 0, pinned = 0, device = 0;

  void Report(char const* phase) const {
    amrex::AllPrint() << "LBM_OUTPUT_STORAGE phase=" << phase
                      << " rank=" << amrex::ParallelDescriptor::MyProc()
                      << " host_bytes=" << host << " pinned_bytes=" << pinned
                      << " device_bytes=" << device << '\n';
  }
};
} // namespace lbm3d
#endif
