#ifndef LBM3D_EB_WALL_SAMPLING_H_
#define LBM3D_EB_WALL_SAMPLING_H_

#include "EbTransport.H"
#include <AMReX_BoxIterator.H>
#include <AMReX_MultiCutFab.H>
#include <AMReX_MultiFab.H>
#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <map>
#include <vector>
#if LBM_ENABLE_TEST_HOOKS
#include <cstdlib>
#include <stdexcept>
#include <string_view>
#endif

namespace lbm3d::preprocess {

// Coordinates and distances use transport cells. Cell addresses are global,
// independent of the DistributionMapping used for preprocessing.
struct WallSample {
  using Cell = amrex::IntVect;
  struct Entry {
    Cell cell;
    double weight;
  };
  Cell facet;
  double distance = 0;
  int count = 0;
  bool simplex = false;
  bool extended = false;
  double tangent_shift = 0;
  std::array<Entry, 8> support{};
};

class WallSampling {
  using Cell = amrex::IntVect;
  using Point = case_io::Point3;
  amrex::Array4<amrex::EBCellFlag const> m_flags;
  amrex::Array4<double const> m_phi, m_normal, m_volume, m_fluid_center,
      m_wall_center;
  std::array<amrex::Array4<double const>, 3> m_area, m_edge;
  int m_steps;
  amrex::Box m_valid;
  amrex::BoxArray const& m_patches;

  // Use the same EB2 edge endpoints as EbGeometry::MakeFacet. A shared
  // face has a single aperture, even when the adjacent tangent planes
  // disagree. Reject ambiguous or degenerate cut faces.
  bool Open(Cell const& face, int axis, Point const& position) const {
    double const area = m_area[axis](face);
    if (area == 1)
      return true;
    if (!(area > 0 && area < 1))
      return false;
    int const u = (axis + 1) % 3, v = (axis + 2) % 3;
    std::array<Point, 2> ends{};
    int count = 0;
    for (int d : {u, v}) {
      for (int side : {0, 1}) {
        Cell lo = face;
        lo[d == u ? v : u] += side;
        double const c = m_edge[d](lo);
        if (c == 1 || c == -1)
          continue;
        auto const hi = lo + Cell::TheDimensionVector(d);
        double const t = 2 * c + (m_phi(lo) < m_phi(hi) ? 1. : 0.);
        if (!(t >= 0 && t <= 1) || count == 2)
          return false;
        auto& vertex = ends[count++];
        vertex[d] = t;
        vertex[d == u ? v : u] = side;
      }
    }
    if (count != 2)
      return false;
    auto cross = [&](double x, double y) {
      return (ends[1][u] - ends[0][u]) * (y - ends[0][v]) -
             (ends[1][v] - ends[0][v]) * (x - ends[0][u]);
    };
    double const hit = cross(position[u] - face[u], position[v] - face[v]);
    for (int i : {0, 1})
      for (int j : {0, 1}) {
        auto corner = face;
        corner[u] += i;
        corner[v] += j;
        if (m_phi(corner) < 0 && cross(i, j) * hit > 0)
          return true;
      }
    return false;
  }

  // An endpoint inside an axis-aligned planar cut is unambiguous when
  // opposing EB2 faces are fully open/closed and the volume agrees.
  bool InsideSlab(Cell const& cell, Point const& point) const {
    if (!m_flags(cell).isSingleValued())
      return false;
    for (int d = 0; d < 3; ++d) {
      double const n = m_normal(cell, d);
      if (std::abs(std::abs(n) - 1) > 1.e-14)
        continue;
      auto const high = cell + Cell::TheDimensionVector(d);
      if (m_area[d](cell) != (n > 0 ? 1. : 0.) ||
          m_area[d](high) != (n > 0 ? 0. : 1.))
        continue;
      double const offset = m_wall_center(cell, d);
      if (std::abs(m_volume(cell) - (0.5 + n * offset)) > 1.e-12)
        continue;
      return n * (point[d] * m_steps - cell[d] - 0.5 - offset) < -1.e-12;
    }
    return false;
  }

  // Clip to each fine voxel. A nonzero segment must stay inside the
  // finest patches and enter and leave through EB2 fluid apertures.
  bool Visible(Point const& origin, Point const& end,
               bool wall_origin = true) const {
    Cell lo, hi;
    for (int d = 0; d < 3; ++d) {
      lo[d] = int(std::floor(std::min(origin[d], end[d]) * m_steps));
      hi[d] = int(std::floor(std::max(origin[d], end[d]) * m_steps));
    }
    for (amrex::BoxIterator it(amrex::Box(lo, hi)); it.ok(); ++it) {
      auto const& cell = it();
      double enter = 0, exit = 1;
      for (int d = 0; d < 3; ++d) {
        double const delta = (end[d] - origin[d]) * m_steps;
        if (delta == 0)
          continue;
        double const lower = cell[d] - origin[d] * m_steps;
        double a = lower / delta, b = (lower + 1) / delta;
        if (a > b)
          std::swap(a, b);
        enter = std::max(enter, a);
        exit = std::min(exit, b);
      }
      if (enter >= exit)
        continue;
      if (!m_valid.contains(cell) || !m_patches.contains(cell))
        return false;
      auto const flag = m_flags(cell);
      if (flag.isRegular())
        continue;
      if (!flag.isSingleValued())
        return false;
      for (double t : {enter, exit}) {
        if (t == 1 || (t == 0 && !wall_origin)) {
          if (!InsideSlab(cell, t == 1 ? end : origin))
            return false;
          continue;
        }
        if (t == 0) {
          double dot = 0;
          for (int d = 0; d < 3; ++d)
            dot += (end[d] - origin[d]) * m_normal(cell, d);
          if (!(dot < 0))
            return false;
          continue;
        }
        Point position{};
        for (int d = 0; d < 3; ++d)
          position[d] = (origin[d] + t * (end[d] - origin[d])) * m_steps;
        bool crossed = false;
        for (int d = 0; d < 3; ++d) {
          if (origin[d] == end[d])
            continue;
          double const coord = position[d] - cell[d];
          if (std::abs(coord) > 1.e-12 && std::abs(coord - 1) > 1.e-12)
            continue;
          Cell face = cell;
          if (coord > 0.5)
            ++face[d];
          if (!Open(face, d, position))
            return false;
          crossed = true;
        }
        if (!crossed)
          return false;
      }
    }
    return true;
  }

  bool Regular(Cell const& cell) const {
    auto const box = amrex::refine(amrex::Box(cell, cell), m_steps);
    if (!m_valid.contains(box) || !m_patches.contains(box))
      return false;
    for (amrex::BoxIterator it(box); it.ok(); ++it)
      if (!m_flags(it()).isRegular())
        return false;
    return true;
  }

public:
  // Additional support near a second wall. Use the fluid first moment only
  // for a single plane and an independently resolved fluid centroid.
  bool SourcePosition(Cell const& cell, Point& position) const {
    if (Regular(cell)) {
      for (int d = 0; d < 3; ++d)
        position[d] = cell[d] + 0.5;
      return true;
    }
    auto const box = amrex::refine(amrex::Box(cell, cell), m_steps);
    if (!m_valid.contains(box) || !m_patches.contains(box))
      return false;
    double volume = 0, offset = 0;
    Point normal{};
    bool found = false;
    position = {};
    for (amrex::BoxIterator it(box); it.ok(); ++it) {
      Cell const& c = it();
      auto const flag = m_flags(c);
      if (flag.isCovered())
        continue;
      if (!flag.isRegular()) {
        if (!flag.isSingleValued())
          return false;
        double plane = 0;
        for (int d = 0; d < 3; ++d) {
          if (found && std::abs(normal[d] - m_normal(c, d)) > 1.e-12)
            return false;
          normal[d] = m_normal(c, d);
          plane +=
              normal[d] * (c[d] - box.smallEnd(d) + 0.5 + m_wall_center(c, d));
        }
        if (found && std::abs(plane - offset) > 1.e-12)
          return false;
        found = true;
        offset = plane;
      }
      double const v = m_volume(c);
      volume += v;
      for (int d = 0; d < 3; ++d)
        position[d] += v * (c[d] - box.smallEnd(d) + 0.5 +
                            (flag.isRegular() ? 0. : m_fluid_center(c, d)));
    }
    if (!found || !(volume > 0))
      return false;
    Cell fine;
    for (int d = 0; d < 3; ++d) {
      position[d] = cell[d] + position[d] / (volume * m_steps);
      fine[d] = int(std::floor(position[d] * m_steps));
    }
    return box.contains(fine) &&
           (m_flags(fine).isRegular() || InsideSlab(fine, position));
  }

private:
  static double Det(Point const& a, Point const& b, Point const& c) {
    return a[0] * (b[1] * c[2] - b[2] * c[1]) +
           a[1] * (b[2] * c[0] - b[0] * c[2]) +
           a[2] * (b[0] * c[1] - b[1] * c[0]);
  }
  struct Node {
    Cell cell;
    Point point;
  };
  static Point Offset(Node const& a, Node const& b) {
    return {a.point[0] - b.point[0], a.point[1] - b.point[1],
            a.point[2] - b.point[2]};
  }
  bool Simplex(WallSample& sample, Point const& center, Point const& point,
               bool extend) const {
    Cell nearest;
    for (int d = 0; d < 3; ++d)
      nearest[d] = int(std::floor(point[d]));
    // Keep the 27 local cells and extend only one axis at a time.
    // Cap the search relative to the facet, independently of FAB edges.
    constexpr int capacity = 27 + 3 * 4 * 9;
    std::array<Node, capacity> nodes;
    auto const window =
        amrex::grow(amrex::Box(amrex::coarsen(sample.facet, m_steps),
                               amrex::coarsen(sample.facet, m_steps)),
                    reach);
    int n = 0;
    for (amrex::BoxIterator it(
             amrex::grow(amrex::Box(nearest, nearest), extend ? 3 : 1));
         it.ok(); ++it) {
      auto const& cell = it();
      if (!window.contains(cell))
        continue;
      int far = 0;
      for (int d = 0; d < 3; ++d)
        far += std::abs(cell[d] - nearest[d]) > 1;
      if (far > 1)
        continue;
      Point target{};
      if (SourcePosition(cell, target) && Visible(center, target) &&
          Visible(point, target, false))
        nodes[n++] = {cell, target};
    }
    for (int d = 0; d < 3; ++d) {
      bool below = false, above = false;
      for (int i = 0; i < n; ++i) {
        below |= nodes[i].point[d] <= point[d];
        above |= nodes[i].point[d] >= point[d];
      }
      if (!below || !above)
        return false;
    }
    auto radius = [&](Node const& node) {
      double r = 0;
      for (int d = 0; d < 3; ++d) {
        double const delta = node.point[d] - point[d];
        r += delta * delta;
      }
      return r;
    };
    std::stable_sort(
        nodes.begin(), nodes.begin() + n,
        [&](Node const& a, Node const& b) { return radius(a) < radius(b); });
    // Picking the first tetrahedron breaks mirror symmetry at tied distances.
    // On the nearest shell prefer the deepest interior point (largest
    // minimum barycentric weight). Blend ties without extending the stencil.
    constexpr double weight_tol = 64 * std::numeric_limits<double>::epsilon();
    double const roundoff =
        weight_tol * std::max({1., std::abs(point[0]), std::abs(point[1]),
                               std::abs(point[2])});
    double shell = 0., best = -1.;
    std::array<double, capacity> weights{};
    std::array<WallSample::Entry, 4> compact{};
    for (int l = 3; l < n; ++l) {
      if (best >= 0. && radius(nodes[l]) > shell + roundoff)
        break;
      Point p{};
      for (int d = 0; d < 3; ++d)
        p[d] = point[d] - nodes[l].point[d];
      for (int i = 0; i < l; ++i)
        for (int j = i + 1; j < l; ++j)
          for (int k = j + 1; k < l; ++k) {
            auto const a = Offset(nodes[i], nodes[l]),
                       b = Offset(nodes[j], nodes[l]),
                       c = Offset(nodes[k], nodes[l]);
            double const volume = Det(a, b, c);
            if (std::abs(volume) < 1.e-8)
              continue;
            double const x = Det(p, b, c) / volume, y = Det(a, p, c) / volume,
                         z = Det(a, b, p) / volume, w = 1 - x - y - z;
            double const score = std::min({x, y, z, w});
            if (score < -weight_tol || score < best - weight_tol)
              continue;
            if (best < 0.)
              shell = radius(nodes[l]);
            if (score > best + weight_tol) {
              best = std::max(0., score);
              weights.fill(0.);
              compact = {{{nodes[i].cell, x},
                          {nodes[j].cell, y},
                          {nodes[k].cell, z},
                          {nodes[l].cell, w}}};
            }
            weights[i] += std::max(0., x);
            weights[j] += std::max(0., y);
            weights[k] += std::max(0., z);
            weights[l] += std::max(0., w);
          }
    }
    if (best < 0.)
      return false;
    double total = 0.;
    for (int i = 0; i < n; ++i) {
      if (weights[i] == 0.)
        continue;
      if (sample.count == int(sample.support.size())) {
        // A wider tie cannot be encoded in the EB2 sample record. Retain a
        // complete feasible tetrahedron at the same point rather than truncate
        // its weights.
        sample.count = 0;
        total = 0.;
        for (auto const& entry : compact)
          if (entry.weight > 0.) {
            sample.support[sample.count++] = entry;
            total += entry.weight;
          }
        break;
      }
      total += weights[i];
      sample.support[sample.count++] = {nodes[i].cell, weights[i]};
    }
    for (int i = 0; i < sample.count; ++i)
      sample.support[i].weight /= total;
    sample.simplex = true;
    sample.extended = extend;
    return true;
  }

#if LBM_ENABLE_TEST_HOOKS
  // Only the CPU verification build can promote an existing candidate.
  // Retain both original fallback orders and the support search radius.
  static std::array<double, 7> Prioritize(std::array<double, 7> order,
                                          bool fallback) {
    auto const* value = std::getenv("LBM_TEST_WALL_FIRST");
    if (!value)
      return order;
    std::string_view const name(value);
    if (name == "fallback" && !fallback)
      return order;
    double const y = name == "1" || name == "fallback" ? 1.
                     : name == "2"                     ? 2.
                     : name == "2.5"                   ? 2.5
                                                       : 0.;
    auto const it = std::find(order.begin(), order.end(), y);
    if (it == order.end())
      throw std::invalid_argument(
          "LBM_TEST_WALL_FIRST expects 1, 2, 2.5 or fallback");
    std::rotate(order.begin(), it, it + 1);
    return order;
  }
#endif

public:
  static constexpr int reach = 4;
  WallSampling(amrex::EBFArrayBoxFactory const& factory,
               amrex::MFIter const& tile, int steps, amrex::Box valid,
               amrex::BoxArray const& patches)
      : m_flags(factory.getMultiEBCellFlagFab().const_array(tile)),
        m_phi(factory.getLevelSet().const_array(tile)),
        m_normal(factory.getBndryNormal().const_array(tile)),
        m_volume(factory.getVolFrac().const_array(tile)),
        m_fluid_center(factory.getCentroid().const_array(tile)),
        m_wall_center(factory.getBndryCent().const_array(tile)), m_steps(steps),
        m_valid(valid & amrex::grow(tile.validbox(), steps * reach)),
        m_patches(patches) {
    for (int d = 0; d < 3; ++d) {
      m_area[d] = factory.getAreaFrac()[d]->const_array(tile);
      m_edge[d] = factory.getEdgeCent()[d]->const_array(tile);
    }
  }

  WallSample Build(Cell const& facet, Point const& center,
                   Point const& fluid_normal, bool allow_shift = false) const {
    static constexpr std::array<double, 7> direct{1.5, 1.75, 2., 1.25,
                                                  1.,  2.25, 2.5};
    static constexpr std::array<double, 7> simplex{1.5, 1.75, 2., 2.25,
                                                   2.5, 1.25, 1.};
#if LBM_ENABLE_TEST_HOOKS
    static auto const order = Prioritize(direct, false);
    static auto const simplex_order = Prioritize(simplex, true);
    static auto const shift_order = Prioritize(direct, true);
#else
    constexpr auto const& order = direct;
    constexpr auto const& simplex_order = simplex;
    constexpr auto const& shift_order = direct;
#endif
    for (double y : order) {
      Point point{}, fraction{};
      Cell base;
      for (int d = 0; d < 3; ++d) {
        point[d] = center[d] + y * fluid_normal[d];
        base[d] = int(std::floor(point[d] - 0.5));
        fraction[d] = point[d] - 0.5 - base[d];
      }
      if (!Visible(center, point))
        continue;
      WallSample sample{facet, y};
      bool valid = true;
      for (int mask = 0; mask < 8; ++mask) {
        Cell cell = base;
        double weight = 1;
        Point target{};
        for (int d = 0; d < 3; ++d) {
          bool const high = (mask >> d) & 1;
          cell[d] += int(high);
          weight *= high ? fraction[d] : 1. - fraction[d];
          target[d] = cell[d] + 0.5;
        }
        if (weight == 0)
          continue;
        if (!Regular(cell) || !Visible(center, target)) {
          valid = false;
          break;
        }
        sample.support[sample.count++] = {cell, weight};
      }
      if (valid)
        return sample;
    }
    for (bool extend : {false, true})
      for (double y : simplex_order) {
        Point point{};
        for (int d = 0; d < 3; ++d)
          point[d] = center[d] + y * fluid_normal[d];
        WallSample sample{facet, y};
        if (Visible(center, point) && Simplex(sample, center, point, extend))
          return sample;
      }
    if (!allow_shift)
      return WallSample{facet};
    // At a re-entrant edge the normal ray can lie outside the convex
    // hull of all visible fluid centroids. Search the same normal-distance
    // plane, never extrapolate and never cross a closed aperture.
    for (double shift : {0.125, 0.25, 0.375, 0.5})
      for (double y : shift_order)
        for (int axis = 0; axis < 3; ++axis) {
          double const length = std::sqrt(
              std::max(0., 1. - fluid_normal[axis] * fluid_normal[axis]));
          if (length < 1.e-6)
            continue;
          for (int sign : {-1, 1}) {
            Point point{};
            for (int d = 0; d < 3; ++d)
              point[d] = center[d] + y * fluid_normal[d] +
                         sign * shift *
                             ((d == axis ? 1. : 0.) -
                              fluid_normal[axis] * fluid_normal[d]) /
                             length;
            WallSample sample{facet, y};
            if (Visible(center, point) &&
                Simplex(sample, center, point, true)) {
              sample.tangent_shift = shift;
              return sample;
            }
          }
        }
    return WallSample{facet};
  }
};
} // namespace lbm3d::preprocess
#endif
