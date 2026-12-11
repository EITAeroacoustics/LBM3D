#include <DistributedSurfaceValidation.H>

#include <AMReX.H>
#include <AMReX_ParallelDescriptor.H>

#include <mpi.h>

#include <cassert>
#include <cmath>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <utility>
#include <vector>

namespace {

using lbm3d::preprocess::Point3;
using lbm3d::preprocess::StlShard;
using lbm3d::preprocess::SurfaceTriangle;
using lbm3d::preprocess::Triangle;

std::vector<SurfaceTriangle> Tetrahedron(Point3 const& shift = {}) {
  auto moved = [&](Point3 point) {
    for (int axis = 0; axis < 3; ++axis) {
      point[axis] += shift[axis];
    }
    return point;
  };
  Point3 const a = moved({0.0, 0.0, 0.0});
  Point3 const b = moved({1.0, 0.0, 0.0});
  Point3 const c = moved({0.0, 1.0, 0.0});
  Point3 const d = moved({0.0, 0.0, 1.0});
  return {{0, Triangle{{a, c, b}}},
          {1, Triangle{{a, b, d}}},
          {2, Triangle{{a, d, c}}},
          {3, Triangle{{b, c, d}}}};
}

void Check(std::vector<SurfaceTriangle> const& all, bool should_pass,
           bool vertices_are_fp32 = false) {
  int const rank = amrex::ParallelDescriptor::MyProc();
  int const ranks = amrex::ParallelDescriptor::NProcs();
  StlShard shard;
  shard.triangle_count = all.size();
  shard.vertices_are_fp32 = vertices_are_fp32;
  for (SurfaceTriangle const& triangle : all) {
    if (triangle.id % ranks == static_cast<std::uint64_t>(rank)) {
      shard.triangles.push_back(triangle);
    }
  }
  bool passed = true;
  try {
    lbm3d::preprocess::ValidateDistributedConvexSurface(shard);
  } catch (std::invalid_argument const&) {
    passed = false;
  }
  int result = passed == should_pass;
  int all_ranks_agree = 0;
  MPI_Allreduce(&result, &all_ranks_agree, 1, MPI_INT, MPI_MIN,
                amrex::ParallelDescriptor::Communicator());
  assert(all_ranks_agree == 1);
}

} // namespace

int main(int argc, char* argv[]) {
  int amrex_argc = 1;
  amrex::Initialize(amrex_argc, argv);
  {
    if (argc == 2) {
      auto shard = lbm3d::preprocess::ReadStlShard(
          argv[1], amrex::ParallelDescriptor::Communicator());
      lbm3d::preprocess::ValidateDistributedConvexSurface(shard);
    }
    auto tetrahedron = Tetrahedron();
    Check(tetrahedron, true);

    auto open = tetrahedron;
    open.pop_back();
    Check(open, false);

    auto inverted = tetrahedron;
    std::swap(inverted[0].geometry.vertices[1],
              inverted[0].geometry.vertices[2]);
    Check(inverted, false);

    auto inward = tetrahedron;
    for (auto& triangle : inward) {
      std::swap(triangle.geometry.vertices[1], triangle.geometry.vertices[2]);
    }
    Check(inward, false);

    auto degenerate = tetrahedron;
    degenerate[0].geometry.vertices[1] = degenerate[0].geometry.vertices[0];
    Check(degenerate, false);

    auto nonfinite = tetrahedron;
    nonfinite[0].geometry.vertices[0][0] =
        std::numeric_limits<double>::quiet_NaN();
    Check(nonfinite, false);

    auto dented_tetrahedron = [&](Point3 const& dent) {
      auto surface = tetrahedron;
      Triangle const removed = surface.back().geometry;
      surface.pop_back();
      surface.push_back(
          {3, Triangle{{removed.vertices[0], removed.vertices[1], dent}}});
      surface.push_back(
          {4, Triangle{{removed.vertices[1], removed.vertices[2], dent}}});
      surface.push_back(
          {5, Triangle{{removed.vertices[2], removed.vertices[0], dent}}});
      return surface;
    };
    auto const concave = dented_tetrahedron({0.2, 0.2, 0.2});
    Check(concave, false);
    Check(concave, false, true);

    double const rounded_third = std::nextafter(1.0F / 3.0F, 0.0F);
    Point3 const rounded_dent{rounded_third, rounded_third, rounded_third};
    auto const roundoff_dent = dented_tetrahedron(rounded_dent);
    Check(roundoff_dent, false);
    Check(roundoff_dent, true, true);

    auto disconnected = tetrahedron;
    auto second = Tetrahedron({3.0, 0.0, 0.0});
    for (auto& triangle : second) {
      triangle.id += disconnected.size();
    }
    disconnected.insert(disconnected.end(), second.begin(), second.end());
    Check(disconnected, false);
  }
  amrex::Finalize();
}
