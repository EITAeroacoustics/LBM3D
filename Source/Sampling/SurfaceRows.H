#ifndef LBM3D_SURFACE_ROWS_H_
#define LBM3D_SURFACE_ROWS_H_

#include <AMReX_ParallelDescriptor.H>
#include <cstdint>

namespace lbm3d::surface {

// Archive identities follow geometry order, independent of support-cell
// ownership. Validated panel and node counts fit int. Products need 64 bits.
struct SurfaceRows {
  int first, end;
  constexpr int Count() const { return end - first; }

  static constexpr SurfaceRows ForRank(std::int64_t total, int rank,
                                       int ranks) {
    return {int(total * rank / ranks), int(total * (rank + 1) / ranks)};
  }
  static SurfaceRows Local(std::int64_t total) {
    namespace pd = amrex::ParallelDescriptor;
    return ForRank(total, pd::MyProc(), pd::NProcs());
  }
  // Inverse for an existing row. With fewer rows than ranks, the empty
  // intervals may precede the first owner.
  static constexpr int Owner(std::int64_t row, std::int64_t total, int ranks) {
    return int(((row + 1) * ranks - 1) / total);
  }
};

} // namespace lbm3d::surface
#endif
