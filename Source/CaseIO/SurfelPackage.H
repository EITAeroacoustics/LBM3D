#ifndef LBM3D_SURFEL_PACKAGE_H_
#define LBM3D_SURFEL_PACKAGE_H_

#include <AMReX_BoxArray.H>
#include <AMReX_DistributionMapping.H>

#include <array>
#include <cstdint>
#include <string>
#include <vector>

namespace lbm3d {

struct SurfelFluidCellData {
  std::array<int, 3> cell;
  double volume;
  std::array<double, 3> centroid;
};

struct SurfelOverlapData {
  std::array<int, 3> source_cell;
  double volume;
  std::array<double, 3> centroid;
};

struct SurfelDirectionData {
  std::uint64_t triangle_id;
  std::array<int, 3> surfel_cell;
  int incoming_direction;
  std::array<double, 3> centroid;
  std::array<double, 3> normal;
  double area;
  std::vector<SurfelOverlapData> supports;
};

struct SurfelBoxData {
  int box_id;
  std::vector<SurfelFluidCellData> fluid_cells;
  std::vector<SurfelDirectionData> directions;
};

// Each rank writes or reads only the files for its owned valid boxes. A box
// file exists even when that box has no surfels, so a new mapping can read it.
void WriteSurfelBoxes(std::string const& directory,
                      amrex::BoxArray const& boxes,
                      amrex::DistributionMapping const& mapping,
                      std::vector<SurfelBoxData> const& local_boxes,
                      unsigned write_threads = 1);
std::vector<SurfelBoxData>
ReadSurfelBoxes(std::string const& directory, amrex::BoxArray const& boxes,
                amrex::DistributionMapping const& mapping);
// Read the fluid prefix of one box without allocating its direction records.
std::vector<SurfelFluidCellData>
ReadSurfelFluidCells(std::string const& directory, int box_id);

} // namespace lbm3d

#endif
