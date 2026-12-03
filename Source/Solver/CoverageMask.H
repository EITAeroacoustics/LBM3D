#ifndef LBM3D_COVERAGE_MASK_H_
#define LBM3D_COVERAGE_MASK_H_

#include <AMReX_BoxArray.H>
#include <AMReX_Gpu.H>
#include <AMReX_GpuLaunch.H>
#include <AMReX_MFIter.H>
#include <AMReX_iMultiFab.H>

namespace lbm3d {

// Mark the actual child footprint in the parent's valid cells. This is used
// only for diagnostics; the refinement step keeps its own interface plan.
inline void FillCoveredCellMask(amrex::iMultiFab& mask,
                                amrex::BoxArray const* covered) {
  mask.setVal(0);
  if (covered == nullptr) {
    return;
  }
  for (amrex::MFIter mfi(mask, false); mfi.isValid(); ++mfi) {
    auto const values = mask.array(mfi);
    for (auto const& intersection : covered->intersections(mfi.validbox())) {
      amrex::ParallelFor(intersection.second,
                         [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept {
                           values(i, j, k) = 1;
                         });
    }
  }
  amrex::Gpu::streamSynchronizeAll();
}

} // namespace lbm3d

#endif
