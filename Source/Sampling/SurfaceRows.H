#ifndef LBM3D_SURFACE_ROWS_H_
#define LBM3D_SURFACE_ROWS_H_

#include "SurfaceData.H"
#include "SampleStorage.H"
#include <AMReX_ParallelDescriptor.H>
#include <algorithm>
#include <cstddef>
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
  // Restoration and appends reuse one set of columns across all surfaces.
  static std::size_t WorkspaceElements(std::vector<QuadSurface> const& boxes) {
    std::size_t rows = 0;
    for (auto const& b : boxes)
      rows = std::max(rows, std::size_t(Local(b.panels).Count()));
    return Values{}.size() * rows;
  }
  // GeometryRows owns one typed column at a time alongside the field
  // workspace. A solid's archive partition follows panels, not nodes.
  static std::size_t GeometryBytes(std::vector<QuadSurface> const& boxes) {
    std::size_t peak = 0;
    for (auto const& b : boxes) {
      auto const rows = std::size_t(Local(b.panels).Count());
      auto const& p = b.polygons;
      auto const points =
          p ? p->points.size() : std::size_t(Local(b.nodes).Count());
      auto const indices = p ? p->connectivity.size() : 6 * rows;
      // FP64 xyz, I64 connectivity, three I64 cell indices or FP64 vectors.
      peak = std::max({peak, SampleStorage::Bytes(points, 3 * sizeof(double)),
                       SampleStorage::Bytes(indices, sizeof(std::int64_t)),
                       SampleStorage::Bytes(rows, 3 * sizeof(double))});
    }
    return peak;
  }
  // Inverse for an existing row. With fewer rows than ranks, the empty
  // intervals may precede the first owner.
  static constexpr int Owner(std::int64_t row, std::int64_t total, int ranks) {
    return int(((row + 1) * ranks - 1) / total);
  }
};

} // namespace lbm3d::surface
#endif
