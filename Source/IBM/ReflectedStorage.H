#ifndef LBM3D_IBM_REFLECTED_STORAGE_H_
#define LBM3D_IBM_REFLECTED_STORAGE_H_

#include <AMReX_GpuContainers.H>
#include <cstddef>

namespace lbm3d::ibm::detail {

// Logical payload of owned vectors and boundary plans. sizeof never reads
// device memory, including when a local plan has no entries.
template <class... Arrays> std::size_t PayloadBytes(Arrays const&... arrays) {
  return ((arrays.size() * sizeof(*arrays.data())) + ...);
}

struct ReflectedStorage {
  std::size_t host = 0, device = 0, pinned = 0;
};

// A nonempty plan reports the lowest failure key via Atomic::Min. Reset,
// kernel execution and readback must use the same AMReX stream.
template <class Key> class FirstFailure {
  amrex::Gpu::DeviceVector<Key> device;
  amrex::Gpu::PinnedVector<Key> host;

public:
  void Define() {
    device.resize(1);
    host.resize(1);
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
    bytes.device += PayloadBytes(device);
    bytes.pinned += PayloadBytes(host);
  }
};
} // namespace lbm3d::ibm::detail

#endif
