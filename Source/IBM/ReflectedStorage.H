#ifndef LBM3D_IBM_REFLECTED_STORAGE_H_
#define LBM3D_IBM_REFLECTED_STORAGE_H_

#include <ArrayCapacity.H>
#include <AMReX_GpuContainers.H>
#include <cstddef>

namespace lbm3d::ibm::detail {

// Logical payload of owned vectors and boundary plans. sizeof never reads
// device memory, including when a local plan has no entries.
template <class... Arrays> std::size_t PayloadBytes(Arrays const&... arrays) {
  return ((arrays.size() * sizeof(*arrays.data())) + ...);
}

// Traverse the same owned arrays for logical payload and retained capacity.
struct ReflectedStorage : ArrayCapacity {
  bool retained = false;

  template <class... Arrays>
  void Count(std::size_t& total, Arrays const&... arrays) {
    total = Sum(total,
                retained ? CapacityBytes(arrays...) : PayloadBytes(arrays...));
  }

  template <class Buffers> void Staging(Buffers const& buffers) {
    if (retained)
      Add(buffers.Capacity());
    else
      Add({0, buffers.PinnedBytes(), buffers.DeviceBytes()});
  }
};

// A nonempty plan reports the lowest failure key via Atomic::Min. Reset,
// kernel execution and readback must use the same AMReX stream.
template <class Key> class FirstFailure {
  amrex::Gpu::DeviceVector<Key> device;
  amrex::Gpu::PinnedVector<Key> host;

public:
  void Define() {
    device.resize(1, amrex::GrowthStrategy::Exact);
    host.resize(1, amrex::GrowthStrategy::Exact);
  }

  Key* Reset(Key sentinel) {
    host[0] = sentinel;
    amrex::Gpu::copyAsync(amrex::Gpu::hostToDevice, host.begin(), host.end(),
                          device.begin());
    return device.data();
  }

  Key Finish() {
    amrex::Gpu::copyAsync(amrex::Gpu::deviceToHost, device.begin(),
                          device.end(), host.begin());
    amrex::Gpu::streamSynchronize();
    return host[0];
  }

  void AddStorage(ReflectedStorage& bytes) const {
    bytes.Count(bytes.device, device);
    bytes.Count(bytes.pinned, host);
  }
};
} // namespace lbm3d::ibm::detail

#endif
