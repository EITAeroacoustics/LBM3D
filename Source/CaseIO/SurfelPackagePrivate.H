#ifndef LBM3D_SURFEL_PACKAGE_PRIVATE_H_
#define LBM3D_SURFEL_PACKAGE_PRIVATE_H_

#include <string>

namespace lbm3d::surfel_package_detail {

inline constexpr char const* surfel_version = "LBM3D_SURFELS_V2";

inline std::string BoxPath(std::string const& directory, int box_id) {
  return directory + "/Surfels/Box_" + std::to_string(box_id);
}

inline std::string FacetPath(std::string const& directory, int box_id) {
  return directory + "/SurfelFacets/Box_" + std::to_string(box_id);
}

} // namespace lbm3d::surfel_package_detail

#endif
