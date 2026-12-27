#ifndef LBM3D_DEVICE_TABLE_H_
#define LBM3D_DEVICE_TABLE_H_

#include <AMReX_GpuContainers.H>
#include <vector>

namespace lbm3d::detail {

// Replace the whole table synchronously so the caller can release host storage.
template <class T>
void CopyToDevice(std::vector<T> const& host,
                  amrex::Gpu::DeviceVector<T>& device) {
  device.resize(host.size(), amrex::GrowthStrategy::Exact);
  if (!host.empty())
    amrex::Gpu::copy(amrex::Gpu::hostToDevice, host.begin(), host.end(),
                     device.begin());
}

} // namespace lbm3d::detail
#endif
