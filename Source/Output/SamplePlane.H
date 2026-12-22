#ifndef LBM3D_SAMPLE_PLANE_H_
#define LBM3D_SAMPLE_PLANE_H_

#include "FieldBuffer.H"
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
    int level, block;
    amrex::Box box;
    std::vector<std::uint8_t> kinds;
    std::vector<double> fractions;
  };
  std::size_t visible = 0;
  MeshLayout layout;
  std::vector<Tile> tiles;
};

// Keep the plane batch limit independent of volume readback capacity.
struct PlaneWorkspace {
  std::size_t batch_size = 0;
  std::vector<PlaneCell> cells;
  FieldBuffer<double> encoding;
  std::vector<PlaneLevelView> levels;
};

// Output visible cells at their native refinement level.
void WriteNativePlane(std::vector<LBM3D const*> const& levels,
                      std::vector<amrex::BoxArray> const& covered, int axis,
                      int index, std::string const& path,
                      OutputMask const& mask, PlanePlan& plan,
                      PlaneWorkspace& work, FieldReadback& readback,
                      int first_step);

} // namespace lbm3d

#endif
