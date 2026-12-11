#include "ExtrudedCells.H"
#include "SurfaceRaycast.H"

#include <algorithm>
#include <cassert>
#include <cmath>
#include <set>
#include <stdexcept>
#include <vector>

using lbm3d::preprocess::FirstSurfaceHit;
using lbm3d::preprocess::Point3;
using lbm3d::preprocess::SurfaceTriangle;
using lbm3d::preprocess::Triangle;
using lbm3d::tests::Cell;
using lbm3d::tests::ExtrudedCells;

namespace {

std::vector<SurfaceTriangle> Surface(std::set<Cell> const& cells) {
  std::vector<SurfaceTriangle> surface;
  for (auto const& triangle : ExtrudedCells(cells)) {
    surface.push_back({surface.size(), triangle});
  }
  return surface;
}

std::vector<SurfaceTriangle const*>
Views(std::vector<SurfaceTriangle> const& surface) {
  std::vector<SurfaceTriangle const*> views;
  for (auto const& triangle : surface) {
    views.push_back(&triangle);
  }
  return views;
}

bool Near(double a, double b) { return std::abs(a - b) < 1.0e-12; }

} // namespace

int main() {
  auto const l_shape = Surface({{0, 0, 0}, {1, 0, 0}, {0, 1, 0}});
  auto views = Views(l_shape);
  Point3 const direction{1.0, -1.0, 0.0};

  // The old swept-facet plan assigns half a voxel of support to this solid
  // source cell. Its first surface crossing is an exit at x=1, before the
  // later entry at y=1; the y face must not reflect this source population.
  auto const from_solid = FirstSurfaceHit({0.75, 1.7, 0.37}, direction, views);
  assert(from_solid);
  assert(Near(from_solid->segment_fraction, 0.25));
  assert(Near(from_solid->position[0], 1.0));
  assert(!from_solid->entering_solid);

  auto const from_notch = FirstSurfaceHit({1.2, 1.6, 0.37}, direction, views);
  assert(from_notch);
  assert(Near(from_notch->segment_fraction, 0.6));
  assert(Near(from_notch->position[1], 1.0));
  assert(from_notch->entering_solid);

  std::reverse(views.begin(), views.end());
  auto const reordered = FirstSurfaceHit({0.75, 1.7, 0.37}, direction, views);
  assert(reordered);
  assert(reordered->triangle_id == from_solid->triangle_id);
  assert(reordered->segment_fraction == from_solid->segment_fraction);

  auto const cube = Surface({{0, 0, 0}});
  auto const convex_hit =
      FirstSurfaceHit({-0.5, 0.37, 0.41}, {1.0, 0.0, 0.0}, Views(cube));
  assert(convex_hit);
  assert(Near(convex_hit->segment_fraction, 0.5));
  assert(convex_hit->entering_solid);
  assert(!FirstSurfaceHit({3.0, 3.0, 0.37}, {1.0, 0.0, 0.0}, views));

  bool edge_rejected = false;
  try {
    (void)FirstSurfaceHit({1.5, 1.6, 0.5}, {0.0, -1.0, 0.0}, views);
  } catch (std::invalid_argument const&) {
    edge_rejected = true;
  }
  assert(edge_rejected);

  std::vector<SurfaceTriangle> const ordered_facets{
      {100, Triangle{{Point3{0.2, 0.0, 0.0}, Point3{0.2, 1.0, 0.0},
                      Point3{0.2, 0.0, 1.0}}}},
      {101, Triangle{{Point3{0.8, 0.0, 0.0}, Point3{0.8, 0.4, 0.0},
                      Point3{0.8, 0.0, 0.4}}}}};
  auto far_edge = Views(ordered_facets);
  for (int order = 0; order < 2; ++order) {
    auto const near_hit =
        FirstSurfaceHit({0.0, 0.2, 0.2}, {1.0, 0.0, 0.0}, far_edge);
    assert(near_hit && near_hit->triangle_id == 100);
    assert(Near(near_hit->segment_fraction, 0.2));
    std::reverse(far_edge.begin(), far_edge.end());
  }
}
