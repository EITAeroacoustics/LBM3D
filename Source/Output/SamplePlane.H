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
    // After mesh setup: empty for dense tiles, one kind per cell for
    // masked tiles, or a shorter list of visible Box offsets.
    std::vector<std::uint8_t> kinds;
    std::vector<double> fractions;

    std::size_t ReadCount() const {
      return kinds.empty() ? std::size_t(box.numPts()) : kinds.size();
    }
  };
  std::size_t batch_size = 0;
  MeshLayout layout;
  std::vector<Tile> tiles;
};

// Output visible cells at their native refinement level.
void WriteNativePlane(std::vector<LBM3D const*> const& levels,
                      std::vector<amrex::BoxArray> const& covered, int axis,
                      int index, std::string const& path,
                      OutputMask const& mask, PlanePlan& plan,
                      FieldReadback& readback, int first_step);

} // namespace lbm3d

#endif
