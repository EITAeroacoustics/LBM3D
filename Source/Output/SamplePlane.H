#ifndef LBM3D_SAMPLE_PLANE_H_
#define LBM3D_SAMPLE_PLANE_H_

#include "ScientificOutput.H"
#include "FieldReadback.H"
#include <cstdint>
#include "OutputMask.H"
#include <string>
#include <vector>

namespace amrex {
class BoxArray;
} // namespace amrex

namespace lbm3d {
class LBM3D;
struct PlanePlan {
  struct Tile {
    int level, local;
    amrex::Box box;
    // Host fallback for mixed tiles without cached device offsets.
    // One kind per cell, or a shorter list of visible Box offsets.
    std::vector<std::uint8_t> kinds;
    std::uint32_t first_visible = 0, visible_count = 0;

    std::size_t ReadCount() const {
      if (visible_count)
        return visible_count;
      return kinds.empty() ? std::size_t(box.numPts()) : kinds.size();
    }
  };
  std::size_t batch_size = 0;
  MeshLayout layout;
  std::vector<Tile> tiles;
  amrex::Gpu::DeviceVector<std::uint16_t> visible;
};

// Output visible cells at their native refinement level.
void WriteNativePlane(std::vector<LBM3D const*> const& levels,
                      std::vector<amrex::BoxArray> const& covered, int axis,
                      int index, std::string const& path,
                      OutputMask const& mask, PlanePlan& plan,
                      FieldReadback& readback, int first_step);

} // namespace lbm3d

#endif
