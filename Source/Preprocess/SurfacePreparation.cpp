#include "SurfacePreparation.H"

#include "PreprocessGrid.H"
#include "StlSurface.H"

#include <FixedLevelGeometry.H>

#include <AMReX.H>
#include <AMReX_Geometry.H>
#include <AMReX_ParallelDescriptor.H>
#include <AMReX_Print.H>

#include <mpi.h>

#include <cstdint>
#include <utility>
#include <vector>

namespace lbm3d::preprocess {

RoutedConvexSurface
PrepareRoutedSurface(std::string const& stl_file,
                     std::optional<std::uint64_t> expected_triangle_count,
                     InitialGrid const& grid,
                     std::vector<RefinedLevelInput> const& refined_levels,
                     SurfelTolerances const& tolerances) {
  AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
      !refined_levels.empty(),
      "STL Surfel routing requires at least one refined level.");
  auto shard =
      ReadStlShard(stl_file, amrex::ParallelDescriptor::Communicator());
  if (expected_triangle_count) {
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
        shard.triangle_count == *expected_triangle_count,
        "STL '" + stl_file + "' has " + std::to_string(shard.triangle_count) +
            " triangles; expected " + std::to_string(*expected_triangle_count) +
            ".");
  }

  int const n_levels = static_cast<int>(refined_levels.size()) + 1;
  std::vector<amrex::Geometry> geometries;
  geometries.reserve(n_levels);
  for (int level = 0; level < n_levels; ++level) {
    geometries.push_back(grid::MakeFixedLevelGeometry(grid.Geom(0), level));
  }
  std::vector<amrex::BoxArray> covered_by_child;
  covered_by_child.reserve(n_levels - 1);
  for (int level = 0; level + 1 < n_levels; ++level) {
    covered_by_child.push_back(amrex::coarsen(refined_levels[level].boxes, 2));
  }
  std::vector<SurfaceRoutingLevel> routing_levels;
  routing_levels.reserve(n_levels);
  routing_levels.push_back(
      {&grid.Boxes(), &grid.Mapping(), &geometries[0], &covered_by_child[0]});
  for (int level = 1; level < n_levels; ++level) {
    auto const& refined = refined_levels[level - 1];
    routing_levels.push_back(
        {&refined.boxes, &refined.mapping, &geometries[level],
         level + 1 < n_levels ? &covered_by_child[level] : nullptr});
  }
  std::uint64_t const total_triangles = shard.triangle_count;
  auto surface =
      BuildRoutedConvexSurface(std::move(shard), routing_levels, tolerances);
  std::uint64_t const local_triangles = surface.Triangles().size();
  std::uint64_t maximum_triangles = 0;
  BL_MPI_REQUIRE(MPI_Allreduce(&local_triangles, &maximum_triangles, 1,
                               MPI_UINT64_T, MPI_MAX,
                               amrex::ParallelDescriptor::Communicator()));
  amrex::Print() << "STL facets total=" << total_triangles
                 << " max-rank-routed=" << maximum_triangles << '\n';
  return surface;
}

} // namespace lbm3d::preprocess
