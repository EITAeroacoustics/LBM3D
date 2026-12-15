#ifndef LBM3D_BODY_REGION_H_
#define LBM3D_BODY_REGION_H_
#include <AMReX_Box.H>
#include <string>
#include <vector>
#include <stdexcept>

namespace lbm3d {
// Separate supports include all source cells within a D3Q19 flight of a
// surface. They identify bodies, never replace EB2 geometry or AMReX blocks.
struct BodyRegion {
  std::string name;
  amrex::Box support;
};
inline void ValidateBodyRegions(std::vector<BodyRegion> const& bodies) {
  for (std::size_t i = 0; i < bodies.size(); ++i) {
    auto const& body = bodies[i];
    if (!body.support.ok() || !body.support.cellCentered() ||
        body.name.empty() || body.name[0] < 'a' || body.name[0] > 'z' ||
        body.name.find_first_not_of("abcdefghijklmnopqrstuvwxyz0123456789_") !=
            std::string::npos ||
        (i && body.name <= bodies[i - 1].name))
      throw std::invalid_argument(
          "Invalid stationary body identity or support: " + body.name);
    for (std::size_t j = 0; j < i; ++j)
      if (body.support.intersects(bodies[j].support))
        throw std::invalid_argument(
            "Overlapping finest-level transport supports for " +
            bodies[j].name + " and " + body.name +
            ". Separate the bodies or refine the grid.");
  }
}
} // namespace lbm3d
#endif
