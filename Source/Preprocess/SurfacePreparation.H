#ifndef LBM3D_PREPROCESS_SURFACE_PREPARATION_H_
#define LBM3D_PREPROCESS_SURFACE_PREPARATION_H_

#include "SurfaceRouting.H"

#include <RefinedLevelInput.H>

#include <cstdint>
#include <optional>
#include <string>
#include <vector>

namespace lbm3d::preprocess {

class InitialGrid;

// Read a distributed STL shard and route the convex surface to the blocks
// that need its triangles and supporting planes. Requires a refined level.
RoutedConvexSurface
PrepareRoutedSurface(std::string const& stl_file,
                     std::optional<std::uint64_t> expected_triangle_count,
                     InitialGrid const& grid,
                     std::vector<RefinedLevelInput> const& refined_levels,
                     SurfelTolerances const& tolerances);

} // namespace lbm3d::preprocess

#endif
