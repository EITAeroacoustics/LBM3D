#ifndef LBM3D_SAMPLE_PLANE_H_
#define LBM3D_SAMPLE_PLANE_H_

#include "ScientificOutput.H"
#include "FieldReadback.H"
#include <cstdint>
#include <limits>
#include "OutputMask.H"
#include <span>
#include <string>
#include <vector>

namespace amrex {
class BoxArray;
} // namespace amrex

namespace lbm3d {
struct GridLevel;
struct PlanePlan {
  struct Tile {
    int level, local;
    amrex::Box box;
    // Host fallback for mixed tiles without cached device offsets.
    // Small tiles store visible byte offsets. Larger tiles store a bitmap.
    std::vector<std::uint8_t> kinds;
    std::uint32_t first_visible = 0, visible_count = 0;

    bool FitsByteOffsets() const {
      return box.numPts() <= 1u + std::numeric_limits<std::uint8_t>::max();
    }
    bool HasBitmap() const { return !kinds.empty() && !FitsByteOffsets(); }
    std::size_t ReadCount() const {
      if (visible_count)
        return visible_count;
      return kinds.empty() || HasBitmap() ? std::size_t(box.numPts())
                                          : kinds.size();
    }
  };
  std::size_t batch_size = 0;
  MeshLayout layout;
  std::vector<Tile> tiles;
  amrex::Gpu::DeviceVector<std::uint16_t> visible;
};

// Output visible cells at their native refinement level.
void WriteNativePlane(std::span<GridLevel const> levels,
                      std::vector<amrex::BoxArray> const& covered, int axis,
                      int index, std::string const& path,
                      OutputMask const& mask, PlanePlan& plan,
                      FieldReadback& readback, int first_step);

} // namespace lbm3d

#endif
