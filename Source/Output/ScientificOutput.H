#ifndef LBM3D_SCIENTIFIC_OUTPUT_H_
#define LBM3D_SCIENTIFIC_OUTPUT_H_
#include "MeshLayout.H"
#include <vector>
#include <AMReX_Box.H>
#include <array>
#include <string>
namespace amrex {
class BoxArray;
}

namespace lbm3d {
class LBM3D;
class OutputMask;
// The fixed hierarchy and block ownership are immutable throughout a run.
struct VolumeRegion {
  struct Tile {
    int block;
    amrex::Box box;
  };
  using Batch = std::vector<Tile>;
  int level;
  amrex::Box region;
  std::vector<Batch> batches;
  int rounds;
};
void WriteVolumeXdmf(std::string const& path,
                     std::vector<LBM3D const*> const& levels,
                     const std::vector<amrex::BoxArray>& covered,
                     OutputMask const& mask, std::vector<VolumeRegion>& plan,
                     int first_step = -1);
struct SurfelBoxData;
struct PlaneCell {
  double rho, u[3];
  int level;
  std::array<int, 3> iv{};
  int block = 0;
  double fraction = 1.;
  unsigned char kind = 3;
};
void PublishSeries(std::string const& path);
void WritePlaneXdmf(std::string const& path,
                    std::vector<LBM3D const*> const& levels,
                    std::vector<amrex::BoxArray> const& covered, int axis,
                    int index, std::vector<PlaneCell> const& cells,
                    MeshLayout& layout_plan, int first_step);
void WriteSurfaceXdmf(std::string const& path, LBM3D const& finest,
                      int coarse_step, std::vector<SurfelBoxData> const& boxes,
                      std::vector<std::vector<double>> const& densities,
                      MeshLayout& layout_plan, int first_step);
} // namespace lbm3d
#endif
