#ifndef LBM3D_SURFEL_DATA_H_
#define LBM3D_SURFEL_DATA_H_

#include <array>
#include <cstdint>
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

struct SurfelFacetData {
  std::uint64_t triangle_id;
  std::array<int, 3> surfel_cell;
  std::array<double, 3> normal;
  std::vector<std::array<double, 3>> vertices;
};

struct SurfelBoxData {
  int box_id;
  std::vector<SurfelFluidCellData> fluid_cells;
  std::vector<SurfelDirectionData> directions;
  std::vector<SurfelFacetData> facets;
};

} // namespace lbm3d

#endif
