#ifndef LBM3D_SAMPLE_STORAGE_H_
#define LBM3D_SAMPLE_STORAGE_H_

#include <AMReX_Arena.H>
#include <AMReX_GpuAllocators.H>
#include <AMReX_GpuContainers.H>
#include <AMReX_PODVector.H>
#include <AMReX_ParallelDescriptor.H>
#include <AMReX_Print.H>
#include <cstddef>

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
