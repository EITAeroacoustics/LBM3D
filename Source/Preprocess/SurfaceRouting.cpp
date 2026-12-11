#include "SurfaceRouting.H"
#include "DistributedRecords.H"
#include "DistributedSurfaceValidation.H"
#include "StlSurface.H"

#include <AMReX.H>
#include <AMReX_BoxArray.H>
#include <AMReX_DistributionMapping.H>
#include <AMReX_Geometry.H>
#include <AMReX_ParallelDescriptor.H>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <iterator>
#include <limits>
#include <numeric>
#include <utility>
#include <vector>

namespace lbm3d::preprocess {
namespace {

double Dot(Point3 const& a, Point3 const& b) {
  return a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
}

Point3 PlaneNormal(Triangle const& triangle) {
  Point3 const& a = triangle.vertices[0];
  Point3 const& b = triangle.vertices[1];
  Point3 const& c = triangle.vertices[2];
  return {(b[1] - a[1]) * (c[2] - a[2]) - (b[2] - a[2]) * (c[1] - a[1]),
          (b[2] - a[2]) * (c[0] - a[0]) - (b[0] - a[0]) * (c[2] - a[2]),
          (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])};
}

struct PhysicalBox {
  Point3 lower;
  Point3 upper;
  double cell_width;
  int owner;
};

struct BoxNode {
  Point3 lower;
  Point3 upper;
  double cell_width;
  int first;
  int last;
  int left = -1;
  int right = -1;
};

bool CoveredBy(amrex::Box const& box, amrex::BoxArray const& covered_by_child) {
  amrex::Long covered_points = 0;
  for (auto const& overlap : covered_by_child.intersections(box)) {
    covered_points += overlap.second.numPts();
  }
  return covered_points == box.numPts();
}

class PlaneBoxIndex {
public:
  PlaneBoxIndex(std::vector<SurfaceRoutingLevel> const& levels,
                SurfaceBounds const& surface_bounds) {
    for (SurfaceRoutingLevel const& level : levels) {
      auto const& geometry = *level.geometry;
      for (int box_id = 0; box_id < level.boxes->size(); ++box_id) {
        auto const& box = (*level.boxes)[box_id];
        if (level.covered_by_child != nullptr &&
            CoveredBy(box, *level.covered_by_child)) {
          continue;
        }
        PhysicalBox physical{};
        bool overlaps = true;
        physical.cell_width = 0.0;
        physical.owner = (*level.mapping)[box_id];
        for (int axis = 0; axis < 3; ++axis) {
          double const width = geometry.CellSize(axis);
          physical.lower[axis] =
              geometry.ProbLo(axis) + box.smallEnd(axis) * width;
          physical.upper[axis] =
              geometry.ProbLo(axis) + (box.bigEnd(axis) + 1.0) * width;
          physical.cell_width = std::max(physical.cell_width, width);
          overlaps = overlaps &&
                     physical.lower[axis] <= surface_bounds.upper[axis] &&
                     physical.upper[axis] >= surface_bounds.lower[axis];
        }
        if (overlaps) {
          m_boxes.push_back(physical);
        }
      }
    }
    m_order.resize(m_boxes.size());
    std::iota(m_order.begin(), m_order.end(), 0);
    if (!m_order.empty()) {
      Build(0, static_cast<int>(m_order.size()));
    }
  }

  template <typename Visit>
  void ForInfluenced(Point3 const& normal, double offset, double length,
                     double tolerance_fraction, double coordinate_scale,
                     Visit&& visit) const {
    if (!m_nodes.empty()) {
      Query(0, normal, offset, length, tolerance_fraction, coordinate_scale,
            visit);
    }
  }

private:
  int Build(int first, int last) {
    BoxNode node{};
    node.first = first;
    node.last = last;
    node.lower = m_boxes[m_order[first]].lower;
    node.upper = m_boxes[m_order[first]].upper;
    node.cell_width = 0.0;
    for (int position = first; position < last; ++position) {
      PhysicalBox const& box = m_boxes[m_order[position]];
      node.cell_width = std::max(node.cell_width, box.cell_width);
      for (int axis = 0; axis < 3; ++axis) {
        node.lower[axis] = std::min(node.lower[axis], box.lower[axis]);
        node.upper[axis] = std::max(node.upper[axis], box.upper[axis]);
      }
    }
    int const node_id = static_cast<int>(m_nodes.size());
    m_nodes.push_back(node);
    if (last - first <= 8) {
      return node_id;
    }
    int axis = 0;
    for (int other = 1; other < 3; ++other) {
      if (node.upper[other] - node.lower[other] >
          node.upper[axis] - node.lower[axis]) {
        axis = other;
      }
    }
    int const middle = first + (last - first) / 2;
    std::nth_element(m_order.begin() + first, m_order.begin() + middle,
                     m_order.begin() + last, [&](int a, int b) {
                       double const center_a =
                           m_boxes[a].lower[axis] + m_boxes[a].upper[axis];
                       double const center_b =
                           m_boxes[b].lower[axis] + m_boxes[b].upper[axis];
                       return center_a == center_b ? a < b
                                                   : center_a < center_b;
                     });
    int const left = Build(first, middle);
    int const right = Build(middle, last);
    m_nodes[node_id].left = left;
    m_nodes[node_id].right = right;
    return node_id;
  }

  template <typename Visit>
  void Query(int node_id, Point3 const& normal, double offset, double length,
             double tolerance_fraction, double coordinate_scale,
             Visit const& visit) const {
    BoxNode const& node = m_nodes[node_id];
    Point3 farthest{};
    double scale = coordinate_scale;
    for (int axis = 0; axis < 3; ++axis) {
      farthest[axis] =
          normal[axis] >= 0.0 ? node.upper[axis] : node.lower[axis];
      scale = std::max(
          {scale, std::abs(node.lower[axis]), std::abs(node.upper[axis])});
    }
    double const tolerance =
        length * (tolerance_fraction * node.cell_width +
                  surface_radius_guard_ulps *
                      std::numeric_limits<double>::epsilon() * scale);
    if (Dot(normal, farthest) - offset < -tolerance) {
      return;
    }
    if (node.left >= 0) {
      Query(node.left, normal, offset, length, tolerance_fraction,
            coordinate_scale, visit);
      Query(node.right, normal, offset, length, tolerance_fraction,
            coordinate_scale, visit);
      return;
    }
    for (int position = node.first; position < node.last; ++position) {
      PhysicalBox const& box = m_boxes[m_order[position]];
      Point3 box_farthest{};
      double box_scale = coordinate_scale;
      for (int axis = 0; axis < 3; ++axis) {
        box_farthest[axis] =
            normal[axis] >= 0.0 ? box.upper[axis] : box.lower[axis];
        box_scale = std::max(
            {box_scale, std::abs(box.lower[axis]), std::abs(box.upper[axis])});
      }
      // The parent uses the widest cell for safe pruning; this test only
      // needs the target box's own cell width.
      double const box_tolerance =
          length * (tolerance_fraction * box.cell_width +
                    surface_radius_guard_ulps *
                        std::numeric_limits<double>::epsilon() * box_scale);
      if (Dot(normal, box_farthest) - offset >= -box_tolerance) {
        visit(box.owner);
      }
    }
  }

  std::vector<PhysicalBox> m_boxes;
  std::vector<int> m_order;
  std::vector<BoxNode> m_nodes;
};

std::vector<SurfaceTriangle>
ReceiveTriangles(std::vector<std::vector<char>>&& outgoing) {
  int const ranks = amrex::ParallelDescriptor::NProcs();
  auto received = ExchangeByteChunks(std::move(outgoing));
  std::vector<SurfaceTriangle> local_triangles;
  local_triangles.reserve(received.bytes.size() / sizeof(SurfaceTriangle));
  for (int sender = 0; sender < ranks; ++sender) {
    std::size_t cursor = received.offsets[sender];
    std::size_t const end = received.offsets[sender + 1];
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
        (end - cursor) % sizeof(SurfaceTriangle) == 0,
        "Surface routing received an incomplete triangle record.");
    while (cursor < end) {
      local_triangles.push_back(
          ReadRecord<SurfaceTriangle>(received.bytes, cursor, end));
    }
  }
  std::sort(local_triangles.begin(), local_triangles.end(),
            [](SurfaceTriangle const& a, SurfaceTriangle const& b) {
              return a.id < b.id;
            });
  return local_triangles;
}

} // namespace

std::vector<SurfaceTriangle>
RouteSurfaceTriangles(std::vector<SurfaceTriangle> const& local_shard,
                      std::vector<SurfaceRoutingLevel> const& levels,
                      int guard_cells) {
  AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
      guard_cells >= 0, "Surface routing guard must be nonnegative.");
  int const ranks = amrex::ParallelDescriptor::NProcs();
  std::vector<std::vector<char>> outgoing(ranks);
  std::vector<std::uint64_t> sent_id(ranks,
                                     std::numeric_limits<std::uint64_t>::max());
  std::vector<std::vector<std::uint8_t>> active_boxes;
  active_boxes.reserve(levels.size());
  for (SurfaceRoutingLevel const& level : levels) {
    auto& active = active_boxes.emplace_back(level.boxes->size(), 1);
    if (level.covered_by_child != nullptr) {
      for (int box_id = 0; box_id < level.boxes->size(); ++box_id) {
        active[box_id] =
            !CoveredBy((*level.boxes)[box_id], *level.covered_by_child);
      }
    }
  }
  for (SurfaceTriangle const& triangle : local_shard) {
    for (std::size_t level_id = 0; level_id < levels.size(); ++level_id) {
      SurfaceRoutingLevel const& level = levels[level_id];
      auto const& boxes = *level.boxes;
      auto const& mapping = *level.mapping;
      auto const& geometry = *level.geometry;
      amrex::IntVect lower;
      amrex::IntVect upper;
      bool intersects_domain = true;
      for (int axis = 0; axis < 3; ++axis) {
        double minimum = triangle.geometry.vertices[0][axis];
        double maximum = minimum;
        for (Point3 const& vertex : triangle.geometry.vertices) {
          minimum = std::min(minimum, vertex[axis]);
          maximum = std::max(maximum, vertex[axis]);
        }
        double const first = std::floor((minimum - geometry.ProbLo(axis)) /
                                        geometry.CellSize(axis)) -
                             guard_cells;
        double const last = std::floor((maximum - geometry.ProbLo(axis)) /
                                       geometry.CellSize(axis)) +
                            guard_cells;
        auto const& domain = geometry.Domain();
        if (last < domain.smallEnd(axis) || first > domain.bigEnd(axis)) {
          intersects_domain = false;
          break;
        }
        lower[axis] = static_cast<int>(
            std::max(first, static_cast<double>(domain.smallEnd(axis))));
        upper[axis] = static_cast<int>(
            std::min(last, static_cast<double>(domain.bigEnd(axis))));
      }
      if (!intersects_domain) {
        continue;
      }
      for (auto const& overlap :
           boxes.intersections(amrex::Box(lower, upper))) {
        if (!active_boxes[level_id][overlap.first]) {
          continue;
        }
        int const destination = mapping[overlap.first];
        if (sent_id[destination] != triangle.id) {
          AppendRecord(outgoing[destination], triangle);
          sent_id[destination] = triangle.id;
        }
      }
    }
  }
  return ReceiveTriangles(std::move(outgoing));
}

RoutedSurface::RoutedSurface(std::vector<SurfaceTriangle> triangles,
                             SurfaceBounds bounds)
    : m_triangles(std::move(triangles)), m_bounds(bounds) {}

namespace {

std::vector<SurfaceRoutingLevel>
ActiveSurfaceLevels(SurfaceBounds const& bounds,
                    std::vector<SurfaceRoutingLevel> const& levels) {
  AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
      !levels.empty(), "Routed STL surface requires at least one grid level.");
  auto const& coarse_geometry = *levels.front().geometry;
  for (int axis = 0; axis < 3; ++axis) {
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
        bounds.lower[axis] >
                coarse_geometry.ProbLo(axis) + coarse_geometry.CellSize(axis) &&
            bounds.upper[axis] <
                coarse_geometry.ProbHi(axis) - coarse_geometry.CellSize(axis),
        "Surfel surface must be at least one L0 cell from each domain face.");
  }
  std::vector<SurfaceRoutingLevel> active_levels;
  active_levels.reserve(levels.size());
  for (SurfaceRoutingLevel const& level : levels) {
    if (level.covered_by_child == nullptr ||
        !SurfaceCoveredByChild(bounds, *level.geometry,
                               *level.covered_by_child)) {
      active_levels.push_back(level);
    }
  }
  return active_levels;
}

} // namespace

RoutedSurface
BuildRoutedConvexSurface(StlShard shard,
                         std::vector<SurfaceRoutingLevel> const& levels,
                         SurfelTolerances const& tolerances) {
  ValidateDistributedConvexSurface(shard, tolerances);
  SurfaceBounds const bounds = GlobalSurfaceBounds(shard.triangles);
  auto const active_levels = ActiveSurfaceLevels(bounds, levels);
  auto triangles = RouteSurfaceTriangles(shard.triangles, active_levels);
  auto planes = RouteInfluentialPlanes(shard.triangles, active_levels, bounds,
                                       tolerances);
  // The input shard is no longer needed. Release it before combining the
  // received streams, when several geometry buffers coexist on this rank.
  std::vector<SurfaceTriangle>().swap(shard.triangles);
  triangles.insert(triangles.end(), std::make_move_iterator(planes.begin()),
                   std::make_move_iterator(planes.end()));
  std::vector<SurfaceTriangle>().swap(planes);
  std::sort(triangles.begin(), triangles.end(),
            [](SurfaceTriangle const& a, SurfaceTriangle const& b) {
              return a.id < b.id;
            });
  triangles.erase(
      std::unique(triangles.begin(), triangles.end(),
                  [](SurfaceTriangle const& a, SurfaceTriangle const& b) {
                    return a.id == b.id;
                  }),
      triangles.end());
  return RoutedSurface(std::move(triangles), bounds);
}

RoutedSurface
BuildRoutedClosedSurface(StlShard shard,
                         std::vector<SurfaceRoutingLevel> const& levels) {
  ValidateDistributedClosedSurface(shard);
  SurfaceBounds const bounds = GlobalSurfaceBounds(shard.triangles);
  auto const active_levels = ActiveSurfaceLevels(bounds, levels);
  return RoutedSurface(RouteSurfaceTriangles(shard.triangles, active_levels),
                       bounds);
}

bool SurfaceCoveredByChild(SurfaceBounds const& surface_bounds,
                           amrex::Geometry const& geometry,
                           amrex::BoxArray const& covered_by_child) {
  amrex::IntVect lower;
  amrex::IntVect upper;
  for (int axis = 0; axis < 3; ++axis) {
    lower[axis] = static_cast<int>(
        std::floor((surface_bounds.lower[axis] - geometry.ProbLo(axis)) /
                   geometry.CellSize(axis)));
    upper[axis] = static_cast<int>(
        std::floor((surface_bounds.upper[axis] - geometry.ProbLo(axis)) /
                   geometry.CellSize(axis)));
  }
  amrex::Box const touched(lower, upper);
  return CoveredBy(touched, covered_by_child);
}

std::vector<SurfaceTriangle>
RouteInfluentialPlanes(std::vector<SurfaceTriangle> const& local_shard,
                       std::vector<SurfaceRoutingLevel> const& levels,
                       SurfaceBounds const& surface_bounds,
                       SurfelTolerances const& tolerances) {
  PlaneBoxIndex const boxes(levels, surface_bounds);
  int const ranks = amrex::ParallelDescriptor::NProcs();
  std::vector<std::vector<char>> outgoing(ranks);
  std::vector<std::uint64_t> sent_id(ranks,
                                     std::numeric_limits<std::uint64_t>::max());
  double const tolerance_fraction =
      std::max(tolerances.clipping_fraction,
               fluid_clip_guard_ulps * std::numeric_limits<double>::epsilon());
  for (SurfaceTriangle const& triangle : local_shard) {
    Point3 const normal = PlaneNormal(triangle.geometry);
    double const length = std::sqrt(Dot(normal, normal));
    double const offset = Dot(normal, triangle.geometry.vertices[0]);
    double scale = 1.0;
    for (double coordinate : triangle.geometry.vertices[0]) {
      scale = std::max(scale, std::abs(coordinate));
    }
    boxes.ForInfluenced(normal, offset, length, tolerance_fraction, scale,
                        [&](int destination) {
                          if (sent_id[destination] != triangle.id) {
                            AppendRecord(outgoing[destination], triangle);
                            sent_id[destination] = triangle.id;
                          }
                        });
  }
  return ReceiveTriangles(std::move(outgoing));
}

} // namespace lbm3d::preprocess
