#include <DistributedSurfaceValidation.H>

#include <AMReX.H>
#include <AMReX_ParallelDescriptor.H>

#include <mpi.h>

#include <cassert>
#include <cmath>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string_view>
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

std::vector<SurfaceTriangle> Torus() {
  constexpr int around = 8;
  constexpr int across = 6;
  double const pi = std::acos(-1.0);
  auto vertex = [&](int i, int j) {
    double const u = 2.0 * pi * (i % around) / around;
    double const v = 2.0 * pi * (j % across) / across;
    double const radius = 2.0 + 0.5 * std::cos(v);
    return Point3{5.0 + radius * std::cos(u), radius * std::sin(u),
                  0.5 * std::sin(v)};
  };
  std::vector<SurfaceTriangle> surface;
  for (int i = 0; i < around; ++i) {
    for (int j = 0; j < across; ++j) {
      Point3 const a = vertex(i, j);
      Point3 const b = vertex(i + 1, j);
      Point3 const c = vertex(i + 1, j + 1);
      Point3 const d = vertex(i, j + 1);
      surface.push_back({surface.size(), Triangle{{a, b, c}}});
      surface.push_back({surface.size(), Triangle{{a, c, d}}});
    }
  }
  return surface;
}

std::vector<SurfaceTriangle> FoldedCube() {
  Point3 const a{0.0, 0.0, 0.0};
  Point3 const b{1.0, 0.0, 0.0};
  Point3 const c{1.0, 1.0, 0.0};
  Point3 const d{0.0, 1.0, 0.0};
  Point3 const e{0.0, 0.0, 1.0};
  Point3 const f{1.0, 0.0, 1.0};
  Point3 const g{0.5, 0.5, -0.5};
  Point3 const h{0.0, 1.0, 1.0};
  return {{0, Triangle{{a, c, b}}},  {1, Triangle{{a, d, c}}},
          {2, Triangle{{e, f, g}}},  {3, Triangle{{e, g, h}}},
          {4, Triangle{{a, b, f}}},  {5, Triangle{{a, f, e}}},
          {6, Triangle{{d, h, g}}},  {7, Triangle{{d, g, c}}},
          {8, Triangle{{a, e, h}}},  {9, Triangle{{a, h, d}}},
          {10, Triangle{{b, c, g}}}, {11, Triangle{{b, g, f}}}};
}

void Check(std::vector<SurfaceTriangle> const& all, bool should_pass,
           bool vertices_are_fp32 = false, bool require_convexity = true,
           std::string_view expected_error = {}) {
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
  bool matched_error = expected_error.empty();
  try {
    if (require_convexity) {
      lbm3d::preprocess::ValidateDistributedConvexSurface(shard);
    } else {
      lbm3d::preprocess::ValidateDistributedClosedSurface(shard);
    }
  } catch (std::invalid_argument const& error) {
    passed = false;
    matched_error = expected_error.empty() ||
                    std::string_view(error.what()).find(expected_error) !=
                        std::string_view::npos;
  }
  int result = passed == should_pass && matched_error;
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
    if (argc == 2 || (argc == 3 && std::string_view(argv[1]) == "--closed")) {
      auto shard = lbm3d::preprocess::ReadStlShard(
          argv[argc - 1], amrex::ParallelDescriptor::Communicator());
      if (argc == 3) {
        lbm3d::preprocess::ValidateDistributedClosedSurface(shard);
      } else {
        lbm3d::preprocess::ValidateDistributedConvexSurface(shard);
      }
    }
    auto tetrahedron = Tetrahedron();
    Check(tetrahedron, true);
    Check(tetrahedron, true, false, false);

    auto open = tetrahedron;
    open.pop_back();
    Check(open, false);
    Check(open, false, false, false);

    auto inverted = tetrahedron;
    std::swap(inverted[0].geometry.vertices[1],
              inverted[0].geometry.vertices[2]);
    Check(inverted, false);
    Check(inverted, false, false, false);

    auto inward = tetrahedron;
    for (auto& triangle : inward) {
      std::swap(triangle.geometry.vertices[1], triangle.geometry.vertices[2]);
    }
    Check(inward, false);
    Check(inward, false, false, false);

    auto degenerate = tetrahedron;
    degenerate[0].geometry.vertices[1] = degenerate[0].geometry.vertices[0];
    Check(degenerate, false);
    Check(degenerate, false, false, false);

    auto nonfinite = tetrahedron;
    nonfinite[0].geometry.vertices[0][0] =
        std::numeric_limits<double>::quiet_NaN();
    Check(nonfinite, false);
    Check(nonfinite, false, false, false);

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
    Check(concave, true, true, false);

    double const rounded_third = std::nextafter(1.0F / 3.0F, 0.0F);
    Point3 const rounded_dent{rounded_third, rounded_third, rounded_third};
    auto const roundoff_dent = dented_tetrahedron(rounded_dent);
    Check(roundoff_dent, false);
    Check(roundoff_dent, true, true);
    Check(roundoff_dent, true, true, false);

    auto disconnected = tetrahedron;
    auto second = Tetrahedron({3.0, 0.0, 0.0});
    for (auto& triangle : second) {
      triangle.id += disconnected.size();
    }
    disconnected.insert(disconnected.end(), second.begin(), second.end());
    Check(disconnected, false);
    Check(disconnected, false, false, false);

    // Sphere-like shell plus torus has Euler characteristic 2 but is not
    // connected; the nonconvex gate must inspect facet adjacency.
    auto sphere_and_torus = tetrahedron;
    auto torus = Torus();
    for (auto& triangle : torus) {
      triangle.id += sphere_and_torus.size();
    }
    sphere_and_torus.insert(sphere_and_torus.end(), torus.begin(), torus.end());
    Check(sphere_and_torus, false, false, false, "one connected surface shell");

    // One top corner crosses the bottom face without changing facet topology.
    Check(FoldedCube(), false, false, false, "intersect near");
  }
  amrex::Finalize();
}
