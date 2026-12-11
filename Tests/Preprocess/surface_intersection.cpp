#include <SurfaceIntersection.H>

#include <cassert>

using lbm3d::preprocess::NonadjacentTrianglesIntersect;
using lbm3d::preprocess::Triangle;

int main() {
  Triangle const base{{{{0.0, 0.0, 0.0}, {1.0, 0.0, 0.0}, {0.0, 1.0, 0.0}}}};
  Triangle const transverse{
      {{{0.25, 0.25, -1.0}, {0.25, 0.25, 1.0}, {0.25, 0.75, 0.0}}}};
  Triangle const parallel{
      {{{0.0, 0.0, 1.0}, {1.0, 0.0, 1.0}, {0.0, 1.0, 1.0}}}};
  Triangle const coplanar_overlap{
      {{{0.25, 0.25, 0.0}, {1.25, 0.25, 0.0}, {0.25, 1.25, 0.0}}}};
  Triangle const coplanar_disjoint{
      {{{2.0, 2.0, 0.0}, {3.0, 2.0, 0.0}, {2.0, 3.0, 0.0}}}};
  Triangle const coplanar_touch{
      {{{0.5, 0.5, 0.0}, {1.5, 0.5, 0.0}, {0.5, 1.5, 0.0}}}};
  Triangle const coplanar_miss{
      {{{0.5001, 0.5001, 0.0}, {1.5, 0.5, 0.0}, {0.5, 1.5, 0.0}}}};
  Triangle const shared_vertex{
      {{{0.0, 0.0, 0.0}, {-1.0, 0.0, 0.0}, {0.0, -1.0, 0.0}}}};

  assert(NonadjacentTrianglesIntersect(base, transverse));
  assert(NonadjacentTrianglesIntersect(transverse, base));
  assert(!NonadjacentTrianglesIntersect(base, parallel));
  assert(NonadjacentTrianglesIntersect(base, coplanar_overlap));
  assert(!NonadjacentTrianglesIntersect(base, coplanar_disjoint));
  assert(NonadjacentTrianglesIntersect(base, coplanar_touch));
  assert(!NonadjacentTrianglesIntersect(base, coplanar_miss));
  assert(!NonadjacentTrianglesIntersect(base, shared_vertex));
}
