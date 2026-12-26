#include <DistributedSurfaceIntersection.H>
#include <DistributedSurfaceValidation.H>
#include "TestCheck.H"

#include <AMReX.H>
#include <AMReX_ParallelDescriptor.H>
#include <AMReX_RealBox.H>

#include <mpi.h>

#include <cmath>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>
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
      surface.push_back(
          {static_cast<amrex::Long>(surface.size()), Triangle{{a, b, c}}});
      surface.push_back(
          {static_cast<amrex::Long>(surface.size()), Triangle{{a, c, d}}});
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

// Every rank, including empty shards, must see the same physical endpoints.
// Use unequal spans and a single sign for all occurrences of the zero bound.
void CheckShellBounds() {
  Point3 const lo{-0., -7., 17.125}, hi{2., -3., 17.625};
  StlShard shard;
  shard.triangle_count = 4;
  if (amrex::ParallelDescriptor::MyProc() == 0) {
    for (auto face : Tetrahedron()) {
      for (auto& point : face.geometry.vertices)
        for (int d = 0; d < 3; ++d)
          point[d] = point[d] == 0. ? lo[d] : hi[d];
      shard.triangles.push_back(face);
    }
  }
  auto const bounds =
      lbm3d::preprocess::ValidateDistributedClosedSurface(shard);
  for (int d = 0; d < 3; ++d) {
    LBM_TEST_CHECK(bounds.lo(d) == lo[d]);
    LBM_TEST_CHECK(bounds.hi(d) == hi[d]);
    LBM_TEST_CHECK(bounds.length(d) == hi[d] - lo[d]);
  }
  LBM_TEST_CHECK(std::signbit(bounds.lo(0)));
}

// The two crossing facets both span all eight bins. The other facets
// increase bin resolution but do not touch either test triangle.
void CheckSharedBins(amrex::Long first = 0) {
  namespace pd = amrex::ParallelDescriptor;
  StlShard shard;
  shard.triangle_count = 128;
  for (amrex::Long i = pd::MyProc(); i < shard.triangle_count;
       i += pd::NProcs()) {
    double const x = i / 1024.;
    Point3 a{x, .7, .9}, b{x, .71, .9}, c{x, .7, .91};
    if (i == 0) {
      a = {0, 0, 0};
      b = {1, 1, 0};
      c = {0, 0, 1};
    } else if (i == 1) {
      a = {0, 1, 0};
      b = {1, 0, 0};
      c = {1, 0, 1};
    }
    shard.triangles.push_back({first + i, Triangle{{a, b, c}}});
  }
  bool matched = false;
  try {
    lbm3d::preprocess::ValidateDistributedSurfaceIntersections(
        shard, amrex::RealBox({0., 0., 0.}, {1., 1., 1.}));
  } catch (std::invalid_argument const& error) {
    matched = std::string_view(error.what())
                  .find("STL facets " + std::to_string(first) + " and " +
                        std::to_string(first + 1) + " intersect near") !=
              std::string_view::npos;
  }
  LBM_TEST_CHECK(matched);
}

void Check(std::vector<SurfaceTriangle> const& all, bool should_pass,
           std::string_view expected_error = {}) {
  int const rank = amrex::ParallelDescriptor::MyProc();
  int const ranks = amrex::ParallelDescriptor::NProcs();
  StlShard shard;
  shard.triangle_count = all.size();
  for (SurfaceTriangle const& triangle : all) {
    if ((triangle.id < 0 ? 0 : triangle.id % ranks) == rank) {
      shard.triangles.push_back(triangle);
    }
  }
  bool passed = true;
  bool matched_error = expected_error.empty();
  try {
    lbm3d::preprocess::ValidateDistributedClosedSurface(shard);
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
  LBM_TEST_CHECK(all_ranks_agree == 1);
}

} // namespace

int main(int argc, char* argv[]) {
  int amrex_argc = 1;
  amrex::Initialize(amrex_argc, argv);
  {
    if (argc == 2 || (argc == 3 && std::string_view(argv[1]) == "--closed")) {
      auto shard = lbm3d::preprocess::ReadBinaryStlShard(
          argv[argc - 1], amrex::ParallelDescriptor::Communicator());
      lbm3d::preprocess::ValidateDistributedClosedSurface(shard);
    }
    auto tetrahedron = Tetrahedron();
    Check(tetrahedron, true);
    CheckShellBounds();

    // Local slots need not match the original IDs or start at the seed.
    auto sparse = tetrahedron;
    std::swap(sparse.front(), sparse.back());
    for (auto& face : sparse)
      if (face.id != 0)
        face.id = std::numeric_limits<std::uint32_t>::max() - face.id;
    Check(sparse, true);
    auto out_of_range = tetrahedron;
    out_of_range.back().id = std::numeric_limits<std::uint32_t>::max();
    Check(out_of_range, false, "facet ID outside binary STL range");
    out_of_range.back().id = -1;
    Check(out_of_range, false, "facet ID outside binary STL range");
    sparse.back().id = 1;
    Check(sparse, false, "one connected surface shell");
    sparse.back().id = sparse.front().id;
    Check(sparse, false, "adjacency is incomplete or duplicated");

    auto open = tetrahedron;
    open.pop_back();
    Check(open, false, "closed with consistent face orientation");
    // Only rank zero has a triangle. On a single rank the six endpoints
    // also exceed the initial reservation for three unpaired edges.
    open.resize(1);
    Check(open, false, "closed with consistent face orientation");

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
    Check(degenerate, false, "nonfinite vertices or degenerate triangles");

    auto nonfinite = tetrahedron;
    nonfinite[0].geometry.vertices[0][0] =
        std::numeric_limits<double>::quiet_NaN();
    Check(nonfinite, false, "nonfinite vertices or degenerate triangles");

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
    Check(concave, true);

    double const rounded_third = std::nextafter(1.0F / 3.0F, 0.0F);
    Point3 const rounded_dent{rounded_third, rounded_third, rounded_third};
    auto const roundoff_dent = dented_tetrahedron(rounded_dent);
    Check(roundoff_dent, true);

    auto disconnected = tetrahedron;
    auto second = Tetrahedron({3.0, 0.0, 0.0});
    for (auto& triangle : second) {
      triangle.id += disconnected.size();
    }
    disconnected.insert(disconnected.end(), second.begin(), second.end());
    Check(disconnected, false);

    // Sphere-like shell plus torus has Euler characteristic 2 but is not
    // connected; the nonconvex gate must inspect facet adjacency.
    auto sphere_and_torus = tetrahedron;
    auto torus = Torus();
    for (auto& triangle : torus) {
      triangle.id += sphere_and_torus.size();
    }
    sphere_and_torus.insert(sphere_and_torus.end(), torus.begin(), torus.end());
    Check(sphere_and_torus, false, "one connected surface shell");

    // One top corner crosses the bottom face without changing facet topology.
    Check(FoldedCube(), false, "intersect near");
    CheckSharedBins();
    CheckSharedBins(std::numeric_limits<std::uint32_t>::max() - 128);
  }
  amrex::Finalize();
}
