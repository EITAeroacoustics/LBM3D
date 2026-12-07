#ifndef LBM3D_TEST_VALID_BOX_PACK_H_
#define LBM3D_TEST_VALID_BOX_PACK_H_

#include <AMReX.H>
#include <AMReX_Gpu.H>
#include <AMReX_GpuContainers.H>
#include <AMReX_GpuLaunch.H>
#include <AMReX_MFIter.H>

#include <vector>

namespace lbm3d::test {

template <typename Value, typename FabArray>
std::vector<Value> PackValidBox(FabArray const& distribution, int box_index) {
  for (amrex::MFIter mfi(distribution, false); mfi.isValid(); ++mfi) {
    if (mfi.index() != box_index) {
      continue;
    }
    auto const valid = mfi.validbox();
    amrex::Long const cells = valid.numPts();
    amrex::Long const count = cells * distribution.nComp();
    amrex::Gpu::DeviceVector<Value> device(count);
    auto* packed_device = device.data();
    auto const source = distribution[mfi].const_array();
    auto const lo = valid.smallEnd();
    int const nx = valid.length(0);
    int const ny = valid.length(1);
    amrex::ParallelFor(count, [=] AMREX_GPU_DEVICE(amrex::Long index) noexcept {
      amrex::Long const cell = index % cells;
      int const i = lo[0] + static_cast<int>(cell % nx);
      int const j = lo[1] + static_cast<int>((cell / nx) % ny);
      int const k = lo[2] + static_cast<int>(cell / (amrex::Long(nx) * ny));
      int const q = static_cast<int>(index / cells);
      packed_device[index] = source(i, j, k, q);
    });
    amrex::Gpu::PinnedVector<Value> host(count);
    amrex::Gpu::copy(amrex::Gpu::deviceToHost, device.begin(), device.end(),
                     host.begin());
    amrex::Gpu::streamSynchronizeAll();
    return std::vector<Value>(host.begin(), host.end());
  }
  amrex::Abort("Owned distribution box not found.");
  return {};
}

} // namespace lbm3d::test

#endif
