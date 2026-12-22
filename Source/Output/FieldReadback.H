#ifndef LBM3D_FIELD_READBACK_H_
#define LBM3D_FIELD_READBACK_H_

#include <Moments.H>
#include <AMReX_GpuContainers.H>
#include <cstddef>

namespace lbm3d {
// A serial field writer owns one tile and one batch. Grow only between
// completed batches. No old samples need to survive a resize.
struct FieldReadback {
  amrex::Gpu::DeviceVector<Moments> device;
  amrex::Gpu::PinnedVector<Moments> host;

  void Prepare(std::size_t tile, std::size_t batch) {
    auto grow = [](auto& v, std::size_t n) {
      if (v.size() < n) {
        v.clear();
        v.resize(n, amrex::GrowthStrategy::Exact);
      }
    };
    grow(device, tile);
    grow(host, batch);
  }

  // A single stream orders each copy before the next tile overwrites
  // device. Host ranges must be disjoint until the caller waits.
  void CopyAsync(std::size_t offset, std::size_t count) {
    AMREX_ALWAYS_ASSERT(count <= device.size() && offset <= host.size() &&
                        count <= host.size() - offset);
    amrex::Gpu::copyAsync(amrex::Gpu::deviceToHost, device.begin(),
                          device.begin() + count, host.begin() + offset);
  }
};
} // namespace lbm3d
#endif
