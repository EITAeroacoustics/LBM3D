#include "DistributedPointLocation.H"
#include "ExtrudedCells.H"

#include <AMReX.H>
#include <AMReX_ParallelDescriptor.H>

#include <mpi.h>

#include <algorithm>
#include <array>
#include <cassert>
#include <set>
#include <stdexcept>
#include <vector>

using lbm3d::preprocess::DistributedSolidPointLocation;
using lbm3d::preprocess::Point3;
using lbm3d::preprocess::StlShard;
using lbm3d::preprocess::SurfaceBounds;
using lbm3d::preprocess::SurfaceTriangle;
using lbm3d::preprocess::Triangle;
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
