#include "IntegrationBox.H"
#include <cassert>
#include <map>
#include <limits>

#ifdef NDEBUG
#error "P3 geometry contract requires assertions"
#endif

using namespace lbm3d::surface;
int main() {
  SamplingWindow const window{2, 3, 8};
  assert(window.Valid() && window.Through(3) == 0 && window.Through(8) == 3);
  assert((!SamplingWindow{0, 1, 8}.Valid()));
  assert((!SamplingWindow{-1, 1, 8}.Valid()));
  assert((!SamplingWindow{1, INT_MIN, 8}.Valid()));
  assert((!SamplingWindow{1, 3, 2}.Valid()));
  // Count only. No grid or archive storage at these sizes.
  static_assert(FitsSurface(42949673, 42949673LL * 12));
  static_assert(FitsSurface(59652323, 59652323LL * 12));
  static_assert(!FitsSurface(59652324, 59652324LL * 12));
  static_assert(FitsSurface(max_surface_panels, max_surface_nodes));
  static_assert(!FitsSurface(max_surface_panels + 1, 1));
  static_assert(!FitsSurface(1, max_surface_nodes + 1));
  ArchiveSize payload;
  assert(payload.Add(59989464, 59989466, false));
  assert(payload.Add(59989464, 59989466, false));
  assert(payload.Minimum(0) == 0);
  assert(payload.Minimum(1921873311) > 0);
  // The field data alone still fits; the clock would overflow.
  assert(payload.Minimum(1921873318) < 0);
  assert(payload.Minimum(257, 257) - payload.Minimum(257, 256) == 256 * 8);
  auto snap = [](int, double f) { return f >= .5; };
  IntegrationBox aligned("aligned", {-1, -1, -1}, {0, 0, 0}, {-2, -2, -2},
                         {.5, .5, .5}, 1, snap);
  assert(aligned.size() == 24 && aligned[0].area == .25);
  IntegrationBox small("small", {.1, .2, .3}, {.7, .8, .9}, {}, {1, 1, 1}, 0,
                       snap);
  assert(small.size() == 6 && small.nodes() == 8);
  IntegrationBox box("envelope", {6.25, 6.5, 6.75}, {9.75, 9.5, 9.25}, {},
                     {1, 1, 1}, 0, snap);
  assert(box.size() == 52 && box.nodes() == 54);
  std::map<std::pair<Point, Point>, int> edges;
  Point closure{};
  double area = 0;
  for (int row = 0; row < box.size(); ++row) {
    auto p = box[row];
    Point center{};
    for (int i = 0; i < 4; ++i) {
      assert(box.node(p.nodes[i]) == p.vertices[i]);
      auto a = p.vertices[i], b = p.vertices[(i + 1) % 4];
      ++edges[std::make_pair(a, b)];
      for (int k = 0; k < 3; ++k)
        center[k] += a[k] / 4;
    }
    for (int k = 0; k < 3; ++k) {
      int b = (k + 1) % 3, c = (k + 2) % 3;
      auto side = [&](int i, int j) {
        return p.vertices[i][j] - p.vertices[0][j];
      };
      double oriented = side(1, b) * side(3, c) - side(1, c) * side(3, b);
      assert(std::abs(oriented - p.area * p.normal[k]) < 1.e-13);
      assert(std::abs(center[k] - p.center[k]) < 1.e-13);
      closure[k] += oriented;
    }
    area += p.area;
  }
  for (auto const& [edge, count] : edges) {
    assert(count == 1 && edge.first != edge.second);
    assert(edges.at(std::make_pair(edge.second, edge.first)) == 1);
  }
  assert(std::abs(area - 52.0) < 1.e-12);
  for (double x : closure)
    assert(std::abs(x) < 1.e-13);
  for (double width :
       {0., -1., 1.e-300, std::numeric_limits<double>::quiet_NaN()}) {
    try {
      IntegrationBox bad("bad", {0, 0, 0}, {1, 1, 1}, {}, {width, 1, 1}, 0,
                         snap);
      assert(false);
    } catch (std::invalid_argument const&) {
    }
  }
}
