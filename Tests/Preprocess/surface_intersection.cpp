#include <SurfaceIntersection.H>

#include <cassert>

using lbm3d::preprocess::Triangle;
using lbm3d::preprocess::TrianglesOverlapBeyondSharedBoundary;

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

  assert(TrianglesOverlapBeyondSharedBoundary(base, transverse));
  assert(TrianglesOverlapBeyondSharedBoundary(transverse, base));
  assert(!TrianglesOverlapBeyondSharedBoundary(base, parallel));
  assert(TrianglesOverlapBeyondSharedBoundary(base, coplanar_overlap));
  assert(!TrianglesOverlapBeyondSharedBoundary(base, coplanar_disjoint));
  assert(TrianglesOverlapBeyondSharedBoundary(base, coplanar_touch));
  assert(!TrianglesOverlapBeyondSharedBoundary(base, coplanar_miss));
  assert(!TrianglesOverlapBeyondSharedBoundary(base, shared_vertex));

  Triangle const shared_edge_flat_valid{
      {{{1.0, 0.0, 0.0}, {0.0, 0.0, 0.0}, {0.0, -1.0, 0.0}}}};
  Triangle const shared_edge_fold{
      {{{1.0, 0.0, 0.0}, {0.0, 0.0, 0.0}, {0.0, 0.5, 0.0}}}};
  Triangle const shared_edge_bent{
      {{{1.0, 0.0, 0.0}, {0.0, 0.0, 0.0}, {0.0, 0.5, 1.0}}}};
  Triangle const shared_vertex_overlap{
      {{{0.0, 0.0, 0.0}, {0.5, 0.1, 0.0}, {0.1, 0.5, 0.0}}}};
  Triangle const shared_vertex_crossing{
      {{{0.0, 0.0, 0.0}, {0.5, 0.5, 1.0}, {0.5, 0.5, -1.0}}}};
  Triangle const shared_vertex_bent_valid{
      {{{0.0, 0.0, 0.0}, {-1.0, 0.0, 1.0}, {0.0, -1.0, -1.0}}}};
  assert(!TrianglesOverlapBeyondSharedBoundary(base, shared_edge_flat_valid));
  assert(TrianglesOverlapBeyondSharedBoundary(base, shared_edge_fold));
  assert(!TrianglesOverlapBeyondSharedBoundary(base, shared_edge_bent));
  assert(TrianglesOverlapBeyondSharedBoundary(base, shared_vertex_overlap));
  assert(TrianglesOverlapBeyondSharedBoundary(base, shared_vertex_crossing));
  assert(!TrianglesOverlapBeyondSharedBoundary(base, shared_vertex_bent_valid));
  assert(TrianglesOverlapBeyondSharedBoundary(base, base));
}
