#ifndef LBM3D_INTEGRATION_BOX_H_
#define LBM3D_INTEGRATION_BOX_H_

#include "SurfaceData.H"
#include <array>
#include <climits>
#include <algorithm>
#include <limits>
#include <iomanip>
#include <sstream>
#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <utility>

namespace lbm3d::surface {
class IntegrationBox {
  Point lo, hi, origin, dx;
  std::array<int, 3> first{};
  int layer;

  double coordinate(int a, int i) const {
    if (i == 0)
      return lo[a];
    if (i == n[a])
      return hi[a];
    return origin[a] + (first[a] + i) * dx[a];
  }
  std::array<int, 3> n;
  std::int64_t total = 0;

public:
  std::string name;
  // Each snapped face is a union of whole grid faces.
  template <class Snap>
  IntegrationBox(std::string id, Point lower, Point upper, Point grid_origin,
                 Point cell_size, int level, Snap snap)
      : lo(lower), hi(upper), origin(grid_origin), dx(cell_size), layer(level),
        name(std::move(id)) {
    if (name.empty() || level < 0)
      throw std::invalid_argument(name + " invalid name or level");
    Point smallest{}, largest{};
    for (int a = 0; a < 3; ++a) {
      if (!(lo[a] < hi[a] && dx[a] > 0 && std::isfinite(dx[a])))
        throw std::invalid_argument(name + " invalid grid or extent");
      auto index = [&](double x) {
        double u = (x - origin[a]) / dx[a];
        if (!(u >= 0 && u < INT_MAX - 1))
          throw std::invalid_argument(name + " outside grid or index limit");
        int i = int(std::floor(u));
        // Preserve half-cell ties under the physical-to-grid conversion.
        double tol =
            4 * std::numeric_limits<double>::epsilon() * std::max(1., u);
        double fraction = u - i;
        if (std::abs(fraction - .5) <= tol)
          fraction = .5;
        return i + int(snap(a, fraction));
      };
      first[a] = index(lo[a]);
      n[a] = index(hi[a]) - first[a];
      if (n[a] <= 0)
        throw std::invalid_argument(
            name + " box collapsed after grid alignment on axis " +
            std::to_string(a));
      lo[a] = origin[a] + first[a] * dx[a];
      hi[a] = origin[a] + (first[a] + n[a]) * dx[a];
      double low = coordinate(a, 1) - lo[a],
             high = hi[a] - coordinate(a, n[a] - 1);
      smallest[a] = std::min(low, high);
      largest[a] = std::max({dx[a], low, high});
      if (lo[a] + low * .5 <= lo[a] || hi[a] - high * .5 >= hi[a])
        throw std::invalid_argument(name + " unresolved cut panel");
    }
    for (int a = 0; a < 3; ++a) {
      int b = (a + 1) % 3, c = (a + 2) % 3;
      auto count = std::int64_t(n[b]) * n[c];
      double area = smallest[b] * smallest[c];
      if (count > (max_surface_panels - total) / 2 ||
          !(area > 0 && std::isfinite(largest[b] * largest[c])))
        throw std::invalid_argument(name + " invalid area or MPI count limit");
      total += 2 * count;
    }
  }
  QuadSurface Describe() const {
    QuadSurface out{name,
                    total,
                    nodes(),
                    lo,
                    hi,
                    n,
                    [*this](std::int64_t i) { return node(i); },
                    [*this](std::int64_t i) { return (*this)[i]; }};
    std::ostringstream key;
    key << std::setprecision(17) << layer;
    for (int a = 0; a < 3; ++a)
      key << " " << origin[a] << " " << dx[a] << " " << first[a];
    out.region_binding = key.str();
    return out;
  }
  double extent(int a, bool high) const { return high ? hi[a] : lo[a]; }
  int level() const { return layer; }
  int divisions(int a) const { return n[a]; }
  std::int64_t size() const { return total; }
  // Number boundary nodes by x slabs. Interior slabs store only the yz rim.
  std::int64_t nodes() const { return total + 2; }
  Point node(std::int64_t id) const {
    int slab = (n[1] + 1) * (n[2] + 1), rim = 2 * (n[1] + n[2]);
    int i = 0, j, k;
    if (id >= slab) {
      id -= slab;
      i = std::min(n[0], 1 + int(id / rim));
      id -= (i - 1) * rim;
    }
    if (i == 0 || i == n[0]) {
      j = id / (n[2] + 1);
      k = id % (n[2] + 1);
    } else if (id <= n[2]) {
      j = 0;
      k = id;
    } else {
      id -= n[2] + 1;
      j = std::min(n[1], 1 + int(id / 2));
      k = j == n[1] ? id - 2 * (j - 1) : (id % 2) * n[2];
    }
    Point x{};
    int v[] = {i, j, k};
    for (int a = 0; a < 3; ++a)
      x[a] = coordinate(a, v[a]);
    return x;
  }
  std::int64_t index(int i, int j, int k) const {
    int slab = (n[1] + 1) * (n[2] + 1), rim = 2 * (n[1] + n[2]);
    if (!i)
      return j * (n[2] + 1) + k;
    int start = slab + (i - 1) * rim;
    if (i == n[0])
      return start + j * (n[2] + 1) + k;
    if (!j)
      return start + k;
    return start + n[2] + 1 + 2 * (j - 1) + (j == n[1] ? k : int(k != 0));
  }
  Panel operator[](std::int64_t row) const {
    auto k = row;
    if (k < 0 || k >= total)
      throw std::out_of_range(name + " panel row");
    for (int a = 0; a < 3; ++a) {
      int b = a == 0 ? 1 : 0, c = a == 2 ? 1 : 2;
      auto count = std::int64_t(n[b]) * n[c];
      if (k >= 2 * count) {
        k -= 2 * count;
        continue;
      }
      bool high = k >= count;
      k %= count;
      int i = k / n[c], j = k % n[c];
      double b0 = coordinate(b, i), c0 = coordinate(c, j);
      double db = coordinate(b, i + 1) - b0, dc = coordinate(c, j + 1) - c0;
      Panel p{row, {}, {}, db * dc, {}};
      p.center[a] = high ? hi[a] : lo[a];
      p.normal[a] = high ? 1. : -1.;
      p.center[b] = b0 + .5 * db;
      p.center[c] = c0 + .5 * dc;
      for (int v = 0; v < 4; ++v) {
        int ib = i + (v == 1 || v == 2), ic = j + (v >= 2);
        Point x = p.center;
        x[b] = coordinate(b, ib);
        x[c] = coordinate(c, ic);
        int slot = (high == (a != 1)) ? v : (4 - v) % 4;
        p.vertices[slot] = x;
        int node_id[3];
        node_id[a] = high ? n[a] : 0;
        node_id[b] = ib;
        node_id[c] = ic;
        p.nodes[slot] = index(node_id[0], node_id[1], node_id[2]);
      }
      return p;
    }
    throw std::logic_error(name + " row mapping");
  }
};
} // namespace lbm3d::surface
#endif
