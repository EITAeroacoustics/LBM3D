#ifndef LBM3D_INTEGRATION_BOX_H_
#define LBM3D_INTEGRATION_BOX_H_

#include "SurfaceData.H"
#include <array>
#include <climits>
#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <utility>

namespace lbm3d::surface {
class IntegrationBox {
  Point lo, hi, delta;
  std::array<int, 3> n;
  std::int64_t total = 0;

public:
  std::string name;
  IntegrationBox(std::string id, Point lower, Point upper, double spacing)
      : lo(lower), hi(upper), name(std::move(id)) {
    if (name.empty() || !std::isfinite(spacing) || spacing <= 0)
      throw std::invalid_argument(name + " invalid name or spacing");
    for (int a = 0; a < 3; ++a) {
      double length = hi[a] - lo[a], count = std::ceil(length / spacing);
      if (!(count >= 1 && count <= INT_MAX && std::isfinite(length)))
        throw std::invalid_argument(name + " invalid extent or panel count");
      n[a] = static_cast<int>(count);
      delta[a] = length / n[a];
      if (lo[a] + 0.5 * delta[a] <= lo[a] || hi[a] - 0.5 * delta[a] >= hi[a])
        throw std::invalid_argument(name + " unresolved spacing");
    }
    for (int a = 0; a < 3; ++a) {
      int b = (a + 1) % 3, c = (a + 2) % 3;
      auto count = std::int64_t(n[b]) * n[c];
      double area = delta[b] * delta[c];
      if (count > (INT_MAX / 32 - total) / 2 ||
          !(area > 0 && std::isfinite(area)))
        throw std::invalid_argument(name + " invalid area or MPI count limit");
      total += 2 * count;
    }
  }
  QuadSurface Describe() const {
    return {name,
            total,
            nodes(),
            lo,
            hi,
            n,
            [*this](std::int64_t i) { return node(i); },
            [*this](std::int64_t i) { return (*this)[i]; }};
  }
  double extent(int a, bool high) const { return high ? hi[a] : lo[a]; }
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
      x[a] = v[a] == n[a] ? hi[a] : lo[a] + v[a] * delta[a];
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
      Panel p{row, {}, {}, delta[b] * delta[c], {}};
      p.center[a] = high ? hi[a] : lo[a];
      p.normal[a] = high ? 1. : -1.;
      p.center[b] = lo[b] + (i + .5) * delta[b];
      p.center[c] = lo[c] + (j + .5) * delta[c];
      for (int v = 0; v < 4; ++v) {
        int ib = i + (v == 1 || v == 2), ic = j + (v >= 2);
        Point x = p.center;
        x[b] = ib == n[b] ? hi[b] : lo[b] + ib * delta[b];
        x[c] = ic == n[c] ? hi[c] : lo[c] + ic * delta[c];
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
