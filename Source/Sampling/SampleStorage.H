#ifndef LBM3D_SAMPLE_STORAGE_H_
#define LBM3D_SAMPLE_STORAGE_H_

#include <ArrayCapacity.H>
#include <AMReX_GpuAllocators.H>
#include <AMReX_GpuContainers.H>
#include <AMReX_PODVector.H>
#include <AMReX_ParallelDescriptor.H>
#include <AMReX_Print.H>
#include <algorithm>
#include <cstddef>
#include <limits>

namespace lbm3d {

// Construct only during the AMReX session. Use pageable memory for
// CPU/MPI/HDF5 work and reserve pinning for direct device transfers.
// The producer must overwrite the selected range before the first read.
template <class T>
using SampleHostBuffer =
    amrex::PODVector<T, amrex::PolymorphicArenaAllocator<T>>;

template <class T>
amrex::PolymorphicArenaAllocator<T> SampleHostAllocator(bool pin = false) {
  return amrex::PolymorphicArenaAllocator<T>{pin ? amrex::The_Pinned_Arena()
                                                 : amrex::The_Cpu_Arena()};
}

// The receive prefix may already be in flight. Never resize or fence a
// different stream here. Callers reserve the destination before posting.
template <class T>
void DownloadSamples(amrex::Gpu::DeviceVector<T> const& device,
                     std::size_t count, SampleHostBuffer<T>& host,
                     std::size_t offset = 0) {
  AMREX_ALWAYS_ASSERT(count <= device.size() && offset <= host.size() &&
                      count <= host.size() - offset);
  if (count)
    amrex::Gpu::copy(amrex::Gpu::deviceToHost, device.begin(),
                     device.begin() + count, host.begin() + offset);
}

struct SampleStorage : ArrayCapacity {
  constexpr SampleStorage(std::size_t h = 0, std::size_t p = 0,
                          std::size_t d = 0)
      : ArrayCapacity{h, p, d} {}
  // Collective before AA binding and the first frame. Only hard limits fail.
  void CheckCapacity(bool report) const;

  void Report(char const* phase) const {
    auto const bytes = Physical();
    amrex::AllPrint() << "LBM_OUTPUT_STORAGE phase=" << phase
                      << " rank=" << amrex::ParallelDescriptor::MyProc()
                      << " host_bytes=" << bytes.host
                      << " pinned_bytes=" << bytes.pinned
                      << " device_bytes=" << bytes.device << '\n';
  }
};

} // namespace lbm3d
#endif
