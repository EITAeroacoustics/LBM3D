#include "IntegrationBox.H"
#include <cassert>
#include <map>
#include <limits>

using namespace lbm3d::surface;
int main() {
  IntegrationBox box("envelope", {6.25, 6.5, 6.75}, {9.75, 9.5, 9.25}, 1.1);
  assert(box.size() == 66);
  std::map<std::pair<Point, Point>, int> edges;
  Point closure{};
  double area = 0;
  for (int row = 0; row < box.size(); ++row) {
    auto p = box[row];
    Point center{};
    for (int i = 0; i < 4; ++i) {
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
  assert(std::abs(area - 53.5) < 1.e-12);
  for (double x : closure)
    assert(std::abs(x) < 1.e-13);
  for (double spacing :
       {0., -1., 1.e-300, std::numeric_limits<double>::quiet_NaN()}) {
    try {
      IntegrationBox bad("bad", {0, 0, 0}, {1, 1, 1}, spacing);
      assert(false);
    } catch (std::invalid_argument const&) {
    }
  }
}
