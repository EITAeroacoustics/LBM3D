#ifndef LBM3D_SAMPLE_PLANE_H_
#define LBM3D_SAMPLE_PLANE_H_

#include "ScientificOutput.H"
#include <Moments.H>
#include <AMReX_GpuContainers.H>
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
    std::vector<CellMask> masks;
  };
  std::size_t visible = 0;
  MeshLayout layout;
  std::vector<Tile> tiles;
};

// One serial writer per run. All planes share a device tile, a bounded
// readback batch and the largest local set of visible rows.
struct PlaneWorkspace {
  amrex::Gpu::DeviceVector<Moments> device;
  amrex::Gpu::DeviceVector<CellMask> masks;
  amrex::Gpu::PinnedVector<Moments> host;
  std::vector<PlaneCell> cells;
  std::vector<double> encoding;
  std::vector<PlaneLevelView> levels;
};

// Output visible cells at their native refinement level.
void WriteNativePlane(std::vector<LBM3D const*> const& levels,
                      std::vector<amrex::BoxArray> const& covered, int axis,
                      int index, std::string const& path,
                      OutputMask const& mask, PlanePlan& plan,
                      PlaneWorkspace& work, int first_step);

} // namespace lbm3d

#endif
