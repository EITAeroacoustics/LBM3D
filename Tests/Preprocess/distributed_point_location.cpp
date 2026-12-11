#include "DistributedPointLocation.H"
#include "ExtrudedCells.H"
#include "NonconvexVoxelMoment.H"
#include "NonconvexVoxelPartition.H"
#include "StlSurface.H"

#include <AMReX.H>
#include <AMReX_ParallelDescriptor.H>
#include <AMReX_Print.H>

#include <mpi.h>

#include <algorithm>
#include <array>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <limits>
#include <map>
#include <set>
#include <stdexcept>
#include <vector>

#ifdef __linux__
#include <sys/resource.h>
#endif

using lbm3d::preprocess::DistributedSolidPointLocation;
using lbm3d::preprocess::NonconvexFluidVoxelMoment;
using lbm3d::preprocess::NonconvexSolidVoxelMoment;
using lbm3d::preprocess::NonconvexVoxelCapQueries;
using lbm3d::preprocess::NonconvexVoxelPartition;
using lbm3d::preprocess::Point3;
using lbm3d::preprocess::StlShard;
using lbm3d::preprocess::SurfaceBounds;
using lbm3d::preprocess::SurfaceTriangle;
using lbm3d::preprocess::Triangle;
using lbm3d::preprocess::VoxelBox;
using lbm3d::tests::Cell;
using lbm3d::tests::ExtrudedCells;
using lbm3d::tests::InsideExtrudedCells;

namespace {

void AppendQuad(std::vector<SurfaceTriangle>& faces, Point3 a, Point3 b,
                Point3 c, Point3 d) {
  faces.push_back({faces.size(), Triangle{{a, b, c}}});
  faces.push_back({faces.size(), Triangle{{a, c, d}}});
}

std::vector<SurfaceTriangle> Cube() {
  Point3 const p000{0.0, 0.0, 0.0};
  Point3 const p001{0.0, 0.0, 1.0};
  Point3 const p010{0.0, 1.0, 0.0};
  Point3 const p011{0.0, 1.0, 1.0};
  Point3 const p100{1.0, 0.0, 0.0};
  Point3 const p101{1.0, 0.0, 1.0};
  Point3 const p110{1.0, 1.0, 0.0};
  Point3 const p111{1.0, 1.0, 1.0};
  std::vector<SurfaceTriangle> faces;
  AppendQuad(faces, p000, p001, p011, p010);
  AppendQuad(faces, p100, p110, p111, p101);
  AppendQuad(faces, p000, p100, p101, p001);
  AppendQuad(faces, p010, p011, p111, p110);
  AppendQuad(faces, p000, p010, p110, p100);
  AppendQuad(faces, p001, p101, p111, p011);
  return faces;
}

} // namespace

int main(int argc, char* argv[]) {
  int amrex_argc = 1;
  amrex::Initialize(amrex_argc, argv);
  {
    int const rank = amrex::ParallelDescriptor::MyProc();
    int const ranks = amrex::ParallelDescriptor::NProcs();
    if (argc == 2) {
      StlShard const file_shard = lbm3d::preprocess::ReadStlShard(
          argv[1], amrex::ParallelDescriptor::Communicator());
      Point3 local_lower{std::numeric_limits<double>::max(),
                         std::numeric_limits<double>::max(),
                         std::numeric_limits<double>::max()};
      Point3 local_upper{-std::numeric_limits<double>::max(),
                         -std::numeric_limits<double>::max(),
                         -std::numeric_limits<double>::max()};
      for (SurfaceTriangle const& triangle : file_shard.triangles) {
        for (Point3 const& vertex : triangle.geometry.vertices) {
          for (int axis = 0; axis < 3; ++axis) {
            local_lower[axis] = std::min(local_lower[axis], vertex[axis]);
            local_upper[axis] = std::max(local_upper[axis], vertex[axis]);
          }
        }
      }
      SurfaceBounds bounds{};
      BL_MPI_REQUIRE(MPI_Allreduce(local_lower.data(), bounds.lower.data(), 3,
                                   MPI_DOUBLE, MPI_MIN,
                                   amrex::ParallelDescriptor::Communicator()));
      BL_MPI_REQUIRE(MPI_Allreduce(local_upper.data(), bounds.upper.data(), 3,
                                   MPI_DOUBLE, MPI_MAX,
                                   amrex::ParallelDescriptor::Communicator()));
      double const start = amrex::ParallelDescriptor::second();
      DistributedSolidPointLocation const file_location(file_shard, bounds);
      Point3 const center{0.5 * (bounds.lower[0] + bounds.upper[0]),
                          0.5 * (bounds.lower[1] + bounds.upper[1]),
                          0.5 * (bounds.lower[2] + bounds.upper[2])};
      Point3 const inside{center[0],
                          center[1] + 0.137 * (bounds.upper[1] - center[1]),
                          center[2] + 0.071 * (bounds.upper[2] - center[2])};
      Point3 const outside{bounds.upper[0] + 1.0, inside[1], inside[2]};
      std::vector<Point3> const queries =
          rank == 0 ? std::vector<Point3>{inside, outside}
                    : std::vector<Point3>{};
      auto const states = file_location.Locate(queries);
      if (rank == 0) {
        assert((states == std::vector<char>{1, 0}));
      }
      std::uint64_t const local_copies = file_location.LocalFacetCopies();
      std::uint64_t maximum_copies = 0;
      BL_MPI_REQUIRE(MPI_Allreduce(&local_copies, &maximum_copies, 1,
                                   MPI_UINT64_T, MPI_MAX,
                                   amrex::ParallelDescriptor::Communicator()));
      double const local_seconds = amrex::ParallelDescriptor::second() - start;
      double maximum_seconds = 0.0;
      BL_MPI_REQUIRE(MPI_Allreduce(&local_seconds, &maximum_seconds, 1,
                                   MPI_DOUBLE, MPI_MAX,
                                   amrex::ParallelDescriptor::Communicator()));
      amrex::Print() << "point location facets=" << file_shard.triangle_count
                     << " max-rank-copies=" << maximum_copies
                     << " build-and-two-query-seconds=" << maximum_seconds
                     << '\n';
#ifdef __linux__
      rusage usage{};
      assert(getrusage(RUSAGE_SELF, &usage) == 0);
      long const local_peak_kib = usage.ru_maxrss;
      long maximum_peak_kib = 0;
      BL_MPI_REQUIRE(MPI_Allreduce(&local_peak_kib, &maximum_peak_kib, 1,
                                   MPI_LONG, MPI_MAX,
                                   amrex::ParallelDescriptor::Communicator()));
      amrex::Print() << "point location max-rank-process-peak-kib="
                     << maximum_peak_kib << '\n';
#endif
    }
    auto const all_faces = Cube();
    StlShard shard;
    shard.triangle_count = all_faces.size();
    for (SurfaceTriangle const& triangle : all_faces) {
      if (triangle.id % ranks == static_cast<unsigned>(rank)) {
        shard.triangles.push_back(triangle);
      }
    }
    DistributedSolidPointLocation const location(
        shard, SurfaceBounds{{0.0, 0.0, 0.0}, {1.0, 1.0, 1.0}});
    std::vector<Point3> points;
    std::vector<char> expected;
    if (rank == 0) {
      points = {{0.5, 0.37, 0.61},
                {1.5, 0.37, 0.61},
                {-0.5, 0.37, 0.61},
                {0.5, 1.5, 0.61}};
      expected = {1, 0, 0, 0};
    } else if (rank >= 2) {
      points = {{0.25, 0.23, 0.77}, {0.5, 0.19, 0.63}};
      expected = {1, 1};
    }
    assert(location.Locate(points) == expected);

    std::set<Cell> const occupied{{0, 0, 0}, {1, 0, 0}, {0, 1, 0}};
    auto const l_triangles = ExtrudedCells(occupied);
    StlShard l_shard;
    l_shard.triangle_count = l_triangles.size();
    for (std::size_t id = 0; id < l_triangles.size(); ++id) {
      if (id % ranks == static_cast<unsigned>(rank)) {
        l_shard.triangles.push_back({id, l_triangles[id]});
      }
    }
    DistributedSolidPointLocation const l_location(
        l_shard, SurfaceBounds{{0.0, 0.0, 0.0}, {2.0, 2.0, 1.0}});
    std::vector<Point3> l_points;
    if (rank == 0) {
      l_points = {{0.5, 0.37, 0.61},
                  {1.5, 0.37, 0.61},
                  {0.37, 1.5, 0.61},
                  {1.5, 1.5, 0.61},
                  {-0.5, 0.37, 0.61}};
    } else if (rank >= 2) {
      l_points = {{0.23, 0.41, 0.73}, {1.37, 0.59, 0.31}};
    }
    auto const l_states = l_location.Locate(l_points);
    assert(l_states.size() == l_points.size());
    for (std::size_t index = 0; index < l_points.size(); ++index) {
      assert(l_states[index] == InsideExtrudedCells(l_points[index], occupied));
    }
    std::array<VoxelBox, 4> const voxels{
        VoxelBox{{0.5, 0.5, 0.0}, {1.5, 1.5, 1.0}},
        VoxelBox{{1.5, 0.5, 0.0}, {2.5, 1.5, 1.0}},
        VoxelBox{{0.5, 1.5, 0.0}, {1.5, 2.5, 1.0}},
        VoxelBox{{1.5, 1.5, 0.0}, {2.5, 2.5, 1.0}}};
    VoxelBox const& voxel = voxels[rank % voxels.size()];
    auto const cap_queries = NonconvexVoxelCapQueries(l_triangles, voxel);
    auto const cap_states = l_location.Locate(cap_queries);
    std::map<Point3, char> lookup;
    for (std::size_t index = 0; index < cap_queries.size(); ++index) {
      lookup[cap_queries[index]] = cap_states[index];
    }
    auto const inside = [&](Point3 const& point) {
      auto const found = lookup.find(point);
      assert(found != lookup.end());
      return found->second != 0;
    };
    auto const solid = NonconvexSolidVoxelMoment(l_triangles, voxel, inside);
    auto const fluid = NonconvexFluidVoxelMoment(l_triangles, voxel, inside);
    std::array<double, 4> const expected_volume{0.75, 0.25, 0.25, 0.0};
    assert(std::abs(solid.volume - expected_volume[rank % voxels.size()]) <
           1.0e-10);
    assert(std::abs(solid.volume + fluid.volume - 1.0) < 1.0e-10);
    NonconvexVoxelPartition const partition(l_triangles, voxel);
    auto const partition_states = l_location.Locate(partition.QueryPoints());
    auto const partition_moments = partition.Evaluate(partition_states);
    assert(std::abs(partition_moments.solid.volume - solid.volume) < 1.0e-10);
    assert(std::abs(partition_moments.fluid.volume - fluid.volume) < 1.0e-10);

    std::vector<Point3> ambiguous;
    if (rank == ranks - 1) {
      ambiguous.push_back({1.0, 0.37, 0.61});
    }
    bool rejected = false;
    try {
      location.Locate(ambiguous);
    } catch (std::invalid_argument const&) {
      rejected = true;
    }
    int local_pass = rejected ? 1 : 0;
    int global_pass = 0;
    BL_MPI_REQUIRE(MPI_Allreduce(&local_pass, &global_pass, 1, MPI_INT, MPI_MIN,
                                 amrex::ParallelDescriptor::Communicator()));
    assert(global_pass == 1);
  }
  amrex::Finalize();
}
