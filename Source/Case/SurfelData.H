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

struct SurfelFacetData {
  std::uint64_t subcell_id;
  std::array<int, 3> surfel_cell;
  std::array<double, 3> normal;
  std::vector<std::array<double, 3>> vertices;
};

struct SurfelBoxData {
  int box_id = 0;
  std::vector<SurfelFluidCellData> fluid_cells;
  std::vector<SurfelFacetData> facets;
};

} // namespace lbm3d

#endif
