#include "FwhPreflight.H"
#include "FwhTopology.H"
#include <AMReX_BoxIterator.H>
#include <AMReX_ParallelDescriptor.H>
#include <algorithm>
#include <map>
#include <set>
#include <sstream>
#include <numeric>
#if LBM_ENABLE_TEST_HOOKS
#include <AMReX_Print.H>
#include <sys/resource.h>
#endif
namespace lbm3d::preprocess::fwh {
namespace {
using namespace amrex;
using Shape = input::FwhShape;
using Edge = std::pair<Id, Id>;
using VertexRows = std::map<Id, std::size_t>;

// Each component has one directed outer loop. Interior links cancel only
// in opposite pairs. Stable face order fixes the FP64 reductions.
void Combine(Surface& output, VertexRows& vertices, CutTile& group) {
  auto& faces = group.facets;
  std::sort(faces.begin(), faces.end(),
            [](auto const& a, auto const& b) { return a.id < b.id; });
  std::vector<std::size_t> parents(faces.size());
  std::iota(parents.begin(), parents.end(), 0);
  auto root = [&](std::size_t i) {
    while (parents[i] != i) {
      parents[i] = parents[parents[i]];
      i = parents[i];
    }
    return i;
  };
  struct Side {
    std::size_t owner;
    bool reversed, paired;
  };
  std::map<Edge, Side> edges;
  std::map<Id, Point> points;
  for (std::size_t i = 0; i < faces.size(); ++i) {
    auto const& f = faces[i];
    for (std::size_t j = 0; j < f.count; ++j) {
      auto const& a = group.corners[f.first + j];
      auto b = group.corners[f.first + (j + 1) % f.count].id;
      auto [position, inserted] = points.try_emplace(a.id, a.position);
      if (!inserted && position->second != a.position)
        throw std::invalid_argument("inconsistent internal vertex");
      auto [it, added] =
          edges.try_emplace(std::minmax(a.id, b), Side{i, a.id > b, false});
      if (!added) {
        auto& side = it->second;
        if (side.paired || side.reversed == (a.id > b) || side.owner == i)
          throw std::invalid_argument("invalid composite edge");
        side.paired = true;
        parents[root(i)] = root(side.owner);
      }
    }
  }
  struct Component {
    std::vector<std::size_t> rows;
    std::map<Id, Id> next;
  };
  std::map<std::size_t, Component> parts;
  for (std::size_t i = 0; i < faces.size(); ++i)
    parts[root(i)].rows.push_back(i);
  for (auto const& [edge, side] : edges) {
    if (side.paired)
      continue;
    auto [a, b] = edge;
    if (side.reversed)
      std::swap(a, b);
    if (!parts[root(side.owner)].next.emplace(a, b).second)
      throw std::invalid_argument("branched contour");
  }
  for (auto& [key, part] : parts) {
    auto f = faces[part.rows.front()];
    auto fail = [&](char const* reason) {
      std::ostringstream message;
      message << reason << " level=" << f.level << " cell=" << f.cell
              << " surfel=" << f.id;
      throw std::invalid_argument(message.str());
    };
    Point area{}, moment{};
    double sum = 0;
    for (auto i : part.rows) {
      auto const& child = faces[i];
      sum += child.area;
      for (int d = 0; d < 3; ++d) {
        area[d] += child.area * child.normal[d];
        moment[d] += child.area * (child.centroid[d] - f.centroid[d]);
      }
    }
    if (part.rows.size() > 1) {
      f.area = std::hypot(area[0], area[1], area[2]);
      if (!(f.area > 1e-12 * sum))
        fail("degenerate area vector");
      for (int d = 0; d < 3; ++d) {
        f.normal[d] = area[d] / f.area;
        f.centroid[d] += moment[d] / sum;
      }
    }
    f.count = part.next.size();
    f.first = output.connectivity.size();
    if (f.count < 3)
      fail("no outer ring");
    Id start = part.next.begin()->first, current = start;
    Point ring{};
    do {
      auto edge = part.next.extract(current);
      if (edge.empty())
        fail("open contour");
      auto const& a = points.at(current);
      auto const& b = points.at(edge.mapped());
      auto [it, added] = vertices.try_emplace(current, output.vertices.size());
      if (added)
        output.vertices.push_back({current, a});
      else if (output.vertices[it->second].position != a)
        fail("inconsistent shared vertex");
      output.connectivity.push_back(it->second);
      for (int d = 0; d < 3; ++d) {
        int j = (d + 1) % 3, k = (d + 2) % 3;
        ring[d] += .5 * ((a[j] - f.centroid[j]) * (b[k] - f.centroid[k]) -
                         (a[k] - f.centroid[k]) * (b[j] - f.centroid[j]));
      }
      current = edge.mapped();
    } while (current != start);
    if (!part.next.empty())
      fail("multiple rings in composite");
    for (int d = 0; d < 3; ++d)
      if (!(std::abs(ring[d] - area[d]) <= 1e-10 * sum + 1e-14))
        fail("outer ring area mismatch");
    output.facets.push_back(Facet{f});
  }
}
// A block wholly inside a surface has no boundary incidence. Test for
// positive-area intersection, including aligned planes on either side.
bool Intersects(input::FwhSurface const& spec, Bounds const& bounds,
                Geometry const& geom, Box const& box) {
  double near2 = 0, far2 = 0;
  bool cap = false, inside = true;
  int positive_overlap = 0;
  for (int d = 0; d < 3; ++d) {
    double a = geom.ProbLo(d) +
               (box.smallEnd(d) - geom.Domain().smallEnd(d)) * geom.CellSize(d);
    double b =
        geom.ProbLo(d) +
        (box.bigEnd(d) + 1 - geom.Domain().smallEnd(d)) * geom.CellSize(d);
    double lo = bounds.lower[d], hi = bounds.upper[d];
    if (a > hi || b < lo)
      return false;
    positive_overlap += a < hi && b > lo;
    if (spec.shape == Shape::Box) {
      if (a <= lo || b >= hi)
        inside = false;
    } else if (spec.shape == Shape::Cylinder && spec.axis == d) {
      cap = (a <= lo || b >= hi);
    } else {
      double x = spec.center[d];
      double nearest = std::clamp(x, a, b) - x,
             farthest = std::max(std::abs(a - x), std::abs(b - x));
      near2 += nearest * nearest;
      far2 += farthest * farthest;
    }
  }
  if (spec.shape == Shape::Box)
    return !inside && positive_overlap >= 2;
  double r2 = spec.radius * spec.radius;
  return near2 < r2 && (cap || far2 > r2);
}
int CuttingLevel(input::FwhSurface const& spec, InitialGrid const& grid) {
  int candidate = grid.finestLevel();
  if (spec.shape == Shape::Implicit)
    return candidate;
  std::set<int> seen;
  while (seen.insert(candidate).second) {
    auto bounds = ActualBounds(spec, candidate, grid.Geom(candidate));
    int level = 0;
    for (int l = grid.finestLevel(); l > 0 && !level; --l) {
      auto const& boxes = grid.boxArray(l);
      for (int i = 0; i < boxes.size(); ++i)
        if (grid.DistributionMap(l)[i] == ParallelDescriptor::MyProc() &&
            Intersects(spec, bounds, grid.Geom(l), boxes[i])) {
          level = l;
          break;
        }
      ParallelDescriptor::ReduceIntMax(level);
    }
    if (level == candidate)
      return level;
    candidate = level;
  }
  throw std::invalid_argument("FW-H alignment cycle surface=" + spec.name);
}
} // namespace
Surface Composite(input::FwhSurface const& spec, InitialGrid const& grid) {
  Surface out{};
  VertexRows vertices;
  int cut = CuttingLevel(spec, grid);
  for (; cut >= 0; --cut) {
    std::array<int, 6> shifts{};
    auto const& g = grid.Geom(cut);
    for (int l = cut; l >= 0; --l) {
      int const factor = 1 << (cut - l);
      auto boxes = refine(grid.boxArray(l), factor);
      BoxArray covered;
      if (l < cut)
        covered = refine(grid.boxArray(l + 1), factor / 2);
#if LBM_ENABLE_TEST_HOOKS
      double const start = amrex::second();
      auto const initial = out.facets.size();
      std::size_t blocks = 0, tile_count = 0, raw_count = 0, pending = 0,
                  peak = 0;
#endif
      int offset = 0;
      for (int k = 0; k <= l; ++k) {
        if (grid.boxArray(k).size() > std::numeric_limits<int>::max() - offset)
          throw std::overflow_error("FW-H block index overflow");
        if (k < l)
          offset += grid.boxArray(k).size();
      }
      using Key = std::array<int, 4>;
      auto const& geom = grid.Geom(l);
      using Groups = std::map<Key, CutTile>;
      Groups groups;
      std::vector<std::vector<Groups::iterator>> ready;
      auto consume = [&](CutTile const& batch, BoxArray const& tiles,
                         int index) {
        if (!index) {
          ready.resize(tiles.size());
#if LBM_ENABLE_TEST_HOOKS
          ++blocks;
#endif
        }
#if LBM_ENABLE_TEST_HOOKS
        ++tile_count;
        raw_count += batch.facets.size();
#endif
        for (auto f : batch.facets) {
          // A closed face on a refinement plane belongs to the finer side.
          // Within a level resolve ties by global cell index, never by rank.
          auto cell = coarsen(f.cell, factor);
          auto lo = cell, hi = cell;
          Key key{};
          for (int d = 0; d < 3; ++d) {
            double x = (f.centroid[d] - geom.ProbLo(d)) / geom.CellSize(d) +
                       geom.Domain().smallEnd(d);
            double tol = 32 * std::numeric_limits<double>::epsilon() *
                         std::max(1., std::abs(x));
            if (std::abs(x - cell[d]) <= tol)
              --lo[d];
            if (std::abs(x - cell[d] - 1.) <= tol)
              ++hi[d];
            if (spec.half_cell)
              key[d] = int(std::floor(x * 2));
          }
          if (l < cut &&
              grid.boxArray(l + 1).intersects(refine(Box(lo, hi), 2))) {
            auto a = f.cell, b = a;
            for (int d = 0; d < 3; ++d) {
              a[d] -= lo[d] < cell[d];
              b[d] += hi[d] > cell[d];
            }
            if (covered.intersects(Box(a, b)))
              continue;
          }
          if (lo != hi || !grid.boxArray(l).contains(cell)) {
            auto hits = grid.boxArray(l).intersections(Box(lo, hi));
            if (hits.empty())
              continue;
            cell = hits.front().second.smallEnd();
            for (auto const& hit : hits)
              if (std::lexicographical_compare(
                      hit.second.smallEnd().getVect(),
                      hit.second.smallEnd().getVect() + 3, cell.getVect(),
                      cell.getVect() + 3))
                cell = hit.second.smallEnd();
          }
          if (!grid.boxArray(l)[f.block].contains(cell))
            continue;
          f.cell = cell;
          f.level = l;
          f.block += offset;
          for (int d = 0; d < 3; ++d)
            key[d] = spec.half_cell
                         ? std::clamp(key[d], 2 * cell[d], 2 * cell[d] + 1)
                         : cell[d];
          key[3] = f.patch;
          auto [it, created] = groups.try_emplace(key);
          if (created) {
            // A face on a cell plane may be cut from either side. Bound
            // every possible contributor in EB lattice coordinates, including
            // one guard cell. No other block can own this grouping key.
            auto local = cell - geom.Domain().smallEnd();
            auto extent = grow(
                refine(Box(local, local), factor * (spec.half_cell ? 2 : 1)),
                1);
            int last = index;
            if (!tiles[index].contains(extent))
              for (auto const& hit : tiles.intersections(extent))
                last = std::max(last, hit.first);
            ready[last].push_back(it);
          }
          auto& group = it->second;
          auto first = batch.corners.begin() + f.first;
          f.first = group.corners.size();
          group.corners.insert(group.corners.end(), first, first + f.count);
          group.facets.push_back(f);
#if LBM_ENABLE_TEST_HOOKS
          ++pending;
#endif
        }
#if LBM_ENABLE_TEST_HOOKS
        peak = std::max(peak, pending + batch.facets.size());
#endif
        for (auto it : ready[index]) {
#if LBM_ENABLE_TEST_HOOKS
          pending -= it->second.facets.size();
#endif
          Combine(out, vertices, it->second);
          groups.erase(it);
        }
        ready[index].clear();
      };
      // Even on L0 the lower-index owner can differ from the EB2 cut
      // block when a plane coincides with a block boundary.
      auto metadata = Cut(spec, cut, g, boxes, grid.DistributionMap(l), shifts,
                          l < cut ? &covered : nullptr,
                          cut > 0 || boxes.size() > 1, consume);
      if (l == cut) {
        out.level = cut;
        out.request = spec;
        out.actual = metadata.actual;
        out.requested = metadata.requested;
        out.shift = metadata.shift;
      }
#if LBM_ENABLE_TEST_HOOKS
      struct rusage usage{};
      getrusage(RUSAGE_SELF, &usage);
      amrex::AllPrint() << "FWH_CUT rank=" << ParallelDescriptor::MyProc()
                        << " level=" << l << " blocks=" << blocks
                        << " tiles=" << tile_count << " raw=" << raw_count
                        << " peak=" << peak
                        << " emitted=" << out.facets.size() - initial
                        << " rss_kib=" << usage.ru_maxrss
                        << " seconds=" << amrex::second() - start
                        << " facet_bytes=" << sizeof(CutFacet)
                        << " final_bytes="
                        << out.facets.capacity() * sizeof(Facet) +
                               out.vertices.capacity() * sizeof(Vertex) +
                               out.connectivity.capacity() * sizeof(std::size_t)
                        << "\n";
#endif
      if (l == cut && cut > 0) {
        Long count = out.facets.size();
        ParallelDescriptor::ReduceLongSum(count);
        if (!count) {
          if (spec.shape != Shape::Implicit)
            throw std::invalid_argument("unresolved FW-H surface " + spec.name);
          break;
        }
      }
      if (l == 0)
        return out;
    }
  }
  throw std::invalid_argument("empty FW-H surface " + spec.name);
}
} // namespace lbm3d::preprocess::fwh
