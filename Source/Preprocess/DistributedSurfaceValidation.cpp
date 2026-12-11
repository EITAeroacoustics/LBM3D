#include "DistributedSurfaceValidation.H"
#include "DistributedRecords.H"
#include "DistributedSurfaceIntersection.H"

#include <AMReX_ParallelDescriptor.H>

#include <mpi.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <tuple>
#include <unordered_map>
#include <vector>

namespace lbm3d::preprocess {
namespace {

struct EdgeRecord {
  Point3 lower;
  Point3 upper;
  Point3 opposite;
  std::uint64_t facet_id;
  int facet_rank;
  bool forward;
};

struct NeighborRecord {
  std::uint64_t facet_id;
  std::uint64_t neighbor_id;
  int neighbor_rank;
};

std::uint64_t HashPoint(Point3 const& point, std::uint64_t hash) {
  constexpr std::uint64_t prime = 1099511628211ULL;
  for (double coordinate : point) {
    std::uint64_t bits = 0;
    if (coordinate != 0.0) {
      std::memcpy(&bits, &coordinate, sizeof(bits));
    }
    for (int byte = 0; byte < 8; ++byte) {
      hash ^= (bits >> (8 * byte)) & 0xffU;
      hash *= prime;
    }
  }
  return hash;
}

std::uint64_t HashEdge(Point3 const& lower, Point3 const& upper) {
  constexpr std::uint64_t offset = 14695981039346656037ULL;
  return HashPoint(upper, HashPoint(lower, offset));
}

Point3 Subtract(Point3 const& a, Point3 const& b) {
  return {a[0] - b[0], a[1] - b[1], a[2] - b[2]};
}

Point3 Cross(Point3 const& a, Point3 const& b) {
  return {a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2],
          a[0] * b[1] - a[1] * b[0]};
}

double Dot(Point3 const& a, Point3 const& b) {
  return a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
}

Point3 EdgeNormal(EdgeRecord const& edge) {
  Point3 const direction = edge.forward ? Subtract(edge.upper, edge.lower)
                                        : Subtract(edge.lower, edge.upper);
  Point3 const opposite = edge.forward ? Subtract(edge.opposite, edge.lower)
                                       : Subtract(edge.opposite, edge.upper);
  return Cross(direction, opposite);
}

bool OutsideNeighbor(EdgeRecord const& edge, Point3 const& neighbor_opposite,
                     bool vertices_are_fp32,
                     SurfelTolerances const& tolerances) {
  Point3 const normal = EdgeNormal(edge);
  Point3 const edge_vector = Subtract(edge.upper, edge.lower);
  double const normal_length = std::sqrt(Dot(normal, normal));
  double const edge_length = std::sqrt(Dot(edge_vector, edge_vector));
  double const distance = Dot(normal, Subtract(neighbor_opposite, edge.lower));
  double allowed_distance = convexity_guard_ulps *
                            std::numeric_limits<double>::epsilon() *
                            edge_length;
  if (vertices_are_fp32) {
    double coordinate_scale = 0.0;
    for (Point3 const& point :
         {edge.lower, edge.upper, edge.opposite, neighbor_opposite}) {
      for (double coordinate : point) {
        coordinate_scale = std::max(coordinate_scale, std::abs(coordinate));
      }
    }
    allowed_distance += tolerances.binary_convexity_roundoff_factor *
                        std::numeric_limits<float>::epsilon() *
                        coordinate_scale;
  }
  return distance > normal_length * allowed_distance;
}

std::vector<EdgeRecord>
ExchangeEdges(std::vector<SurfaceTriangle> const& local_triangles) {
  int const ranks = amrex::ParallelDescriptor::NProcs();
  int const rank = amrex::ParallelDescriptor::MyProc();
  std::vector<std::vector<char>> outgoing(ranks);
  for (SurfaceTriangle const& triangle : local_triangles) {
    auto const& vertices = triangle.geometry.vertices;
    for (int edge = 0; edge < 3; ++edge) {
      Point3 const& from = vertices[edge];
      Point3 const& to = vertices[(edge + 1) % 3];
      EdgeRecord record{};
      record.forward = from < to;
      record.lower = record.forward ? from : to;
      record.upper = record.forward ? to : from;
      record.opposite = vertices[(edge + 2) % 3];
      record.facet_id = triangle.id;
      record.facet_rank = rank;
      int const owner =
          static_cast<int>(HashEdge(record.lower, record.upper) % ranks);
      AppendRecord(outgoing[owner], record);
    }
  }
  auto received = ExchangeByteChunks(std::move(outgoing));
  std::vector<EdgeRecord> edges;
  edges.reserve(received.bytes.size() / sizeof(EdgeRecord));
  for (int sender = 0; sender < ranks; ++sender) {
    std::size_t cursor = received.offsets[sender];
    std::size_t const end = received.offsets[sender + 1];
    if ((end - cursor) % sizeof(EdgeRecord) != 0) {
      throw std::runtime_error("Incomplete distributed STL edge record.");
    }
    while (cursor < end) {
      edges.push_back(ReadRecord<EdgeRecord>(received.bytes, cursor, end));
    }
  }
  std::sort(edges.begin(), edges.end(),
            [](EdgeRecord const& a, EdgeRecord const& b) {
              return std::tie(a.lower, a.upper) < std::tie(b.lower, b.upper);
            });
  return edges;
}

std::uint64_t CountVertices(std::vector<EdgeRecord> const& edges) {
  int const ranks = amrex::ParallelDescriptor::NProcs();
  std::vector<std::vector<char>> outgoing(ranks);
  {
    std::vector<Point3> local_points;
    // A closed manifold contributes two edge records per unique edge.
    local_points.reserve(edges.size());
    for (std::size_t first = 0; first < edges.size();) {
      std::size_t last = first + 1;
      while (last < edges.size() && edges[first].lower == edges[last].lower &&
             edges[first].upper == edges[last].upper) {
        ++last;
      }
      local_points.push_back(edges[first].lower);
      local_points.push_back(edges[first].upper);
      first = last;
    }
    std::sort(local_points.begin(), local_points.end());
    local_points.erase(std::unique(local_points.begin(), local_points.end()),
                       local_points.end());
    for (Point3 const& point : local_points) {
      constexpr std::uint64_t offset = 14695981039346656037ULL;
      int const owner = static_cast<int>(HashPoint(point, offset) % ranks);
      AppendRecord(outgoing[owner], point);
    }
  }
  auto received = ExchangeByteChunks(std::move(outgoing));
  std::vector<Point3> points;
  points.reserve(received.bytes.size() / sizeof(Point3));
  for (int sender = 0; sender < ranks; ++sender) {
    std::size_t cursor = received.offsets[sender];
    std::size_t const end = received.offsets[sender + 1];
    if ((end - cursor) % sizeof(Point3) != 0) {
      throw std::runtime_error("Incomplete distributed STL vertex record.");
    }
    while (cursor < end) {
      points.push_back(ReadRecord<Point3>(received.bytes, cursor, end));
    }
  }
  std::sort(points.begin(), points.end());
  return static_cast<std::uint64_t>(std::unique(points.begin(), points.end()) -
                                    points.begin());
}

void CheckConnected(std::vector<EdgeRecord> const& edges, StlShard const& shard,
                    MPI_Comm comm) {
  int const ranks = amrex::ParallelDescriptor::NProcs();
  int const rank = amrex::ParallelDescriptor::MyProc();
  std::vector<std::vector<char>> outgoing(ranks);
  for (std::size_t first = 0; first < edges.size(); first += 2) {
    EdgeRecord const& a = edges[first];
    EdgeRecord const& b = edges[first + 1];
    AppendRecord(outgoing[a.facet_rank],
                 NeighborRecord{a.facet_id, b.facet_id, b.facet_rank});
    AppendRecord(outgoing[b.facet_rank],
                 NeighborRecord{b.facet_id, a.facet_id, a.facet_rank});
  }
  auto received = ExchangeByteChunks(std::move(outgoing));
  std::unordered_map<std::uint64_t, std::size_t> local_index;
  local_index.reserve(shard.triangles.size());
  for (std::size_t index = 0; index < shard.triangles.size(); ++index) {
    local_index.emplace(shard.triangles[index].id, index);
  }
  std::vector<std::array<NeighborRecord, 3>> neighbors(shard.triangles.size());
  std::vector<unsigned char> degree(shard.triangles.size(), 0);
  int local_error = local_index.size() != shard.triangles.size();
  for (int sender = 0; sender < ranks; ++sender) {
    std::size_t cursor = received.offsets[sender];
    std::size_t const end = received.offsets[sender + 1];
    if ((end - cursor) % sizeof(NeighborRecord) != 0) {
      local_error = 1;
      continue;
    }
    while (cursor < end) {
      NeighborRecord const record =
          ReadRecord<NeighborRecord>(received.bytes, cursor, end);
      auto const position = local_index.find(record.facet_id);
      if (position == local_index.end() || degree[position->second] == 3) {
        local_error = 1;
      } else {
        neighbors[position->second][degree[position->second]++] = record;
      }
    }
  }
  for (unsigned char count : degree) {
    local_error |= count != 3;
  }
  int error = 0;
  BL_MPI_REQUIRE(
      MPI_Allreduce(&local_error, &error, 1, MPI_INT, MPI_MAX, comm));
  if (error) {
    throw std::invalid_argument(
        "Distributed STL facet adjacency is incomplete or duplicated.");
  }

  std::vector<unsigned char> reached(shard.triangles.size(), 0);
  std::vector<std::size_t> queue;
  if (auto const seed = local_index.find(0); seed != local_index.end()) {
    reached[seed->second] = 1;
    queue.push_back(seed->second);
  }
  std::size_t next = 0;
  for (;;) {
    std::vector<std::vector<char>> frontier(ranks);
    while (next < queue.size()) {
      for (NeighborRecord const& neighbor : neighbors[queue[next++]]) {
        if (neighbor.neighbor_rank == rank) {
          std::size_t const index = local_index.at(neighbor.neighbor_id);
          if (!reached[index]) {
            reached[index] = 1;
            queue.push_back(index);
          }
        } else {
          AppendRecord(frontier[neighbor.neighbor_rank], neighbor.neighbor_id);
        }
      }
    }
    auto incoming = ExchangeByteChunks(std::move(frontier));
    for (int sender = 0; sender < ranks; ++sender) {
      std::size_t cursor = incoming.offsets[sender];
      std::size_t const end = incoming.offsets[sender + 1];
      while (cursor < end) {
        std::uint64_t const id =
            ReadRecord<std::uint64_t>(incoming.bytes, cursor, end);
        std::size_t const index = local_index.at(id);
        if (!reached[index]) {
          reached[index] = 1;
          queue.push_back(index);
        }
      }
    }
    int const local_pending = next < queue.size();
    int pending = 0;
    BL_MPI_REQUIRE(
        MPI_Allreduce(&local_pending, &pending, 1, MPI_INT, MPI_MAX, comm));
    if (!pending) {
      break;
    }
  }
  std::uint64_t local_reached = queue.size();
  std::uint64_t total_reached = 0;
  BL_MPI_REQUIRE(MPI_Allreduce(&local_reached, &total_reached, 1, MPI_UINT64_T,
                               MPI_SUM, comm));
  if (total_reached != shard.triangle_count) {
    throw std::invalid_argument(
        "Distributed STL must contain one connected surface shell.");
  }
}

} // namespace

SurfaceBounds
GlobalSurfaceBounds(std::vector<SurfaceTriangle> const& local_shard) {
  SurfaceBounds bounds{{std::numeric_limits<double>::infinity(),
                        std::numeric_limits<double>::infinity(),
                        std::numeric_limits<double>::infinity()},
                       {-std::numeric_limits<double>::infinity(),
                        -std::numeric_limits<double>::infinity(),
                        -std::numeric_limits<double>::infinity()}};
  for (SurfaceTriangle const& triangle : local_shard) {
    for (Point3 const& vertex : triangle.geometry.vertices) {
      for (int axis = 0; axis < 3; ++axis) {
        bounds.lower[axis] = std::min(bounds.lower[axis], vertex[axis]);
        bounds.upper[axis] = std::max(bounds.upper[axis], vertex[axis]);
      }
    }
  }
  MPI_Comm const comm = amrex::ParallelDescriptor::Communicator();
  BL_MPI_REQUIRE(MPI_Allreduce(MPI_IN_PLACE, bounds.lower.data(), 3, MPI_DOUBLE,
                               MPI_MIN, comm));
  BL_MPI_REQUIRE(MPI_Allreduce(MPI_IN_PLACE, bounds.upper.data(), 3, MPI_DOUBLE,
                               MPI_MAX, comm));
  if (!std::isfinite(bounds.lower[0]) || !std::isfinite(bounds.upper[0])) {
    throw std::invalid_argument("STL geometry has no finite triangles.");
  }
  return bounds;
}

namespace {

void ValidateDistributedSurface(StlShard const& shard,
                                SurfelTolerances const& tolerances,
                                bool require_convexity) {
  MPI_Comm const comm = amrex::ParallelDescriptor::Communicator();
  int local_invalid = 0;
  for (SurfaceTriangle const& triangle : shard.triangles) {
    auto const& vertices = triangle.geometry.vertices;
    for (Point3 const& vertex : vertices) {
      for (double coordinate : vertex) {
        local_invalid |= !std::isfinite(coordinate);
      }
    }
    if (!local_invalid) {
      Point3 const normal = Cross(Subtract(vertices[1], vertices[0]),
                                  Subtract(vertices[2], vertices[0]));
      local_invalid |= !(Dot(normal, normal) > 0.0);
    }
  }
  int invalid = 0;
  BL_MPI_REQUIRE(
      MPI_Allreduce(&local_invalid, &invalid, 1, MPI_INT, MPI_MAX, comm));
  if (invalid) {
    throw std::invalid_argument(
        "Distributed STL has nonfinite vertices or degenerate triangles.");
  }
  std::uint64_t local_count = shard.triangles.size();
  std::uint64_t count = 0;
  BL_MPI_REQUIRE(
      MPI_Allreduce(&local_count, &count, 1, MPI_UINT64_T, MPI_SUM, comm));
  if (count == 0 || count != shard.triangle_count) {
    throw std::invalid_argument(
        "Distributed STL facet count does not match its binary header.");
  }
  SurfaceBounds const bounds = GlobalSurfaceBounds(shard.triangles);
  Point3 origin{};
  for (int axis = 0; axis < 3; ++axis) {
    origin[axis] =
        bounds.lower[axis] + 0.5 * (bounds.upper[axis] - bounds.lower[axis]);
  }
  double local_volume = 0.0;
  for (SurfaceTriangle const& triangle : shard.triangles) {
    auto const& vertices = triangle.geometry.vertices;
    Point3 const a = Subtract(vertices[0], origin);
    Point3 const b = Subtract(vertices[1], origin);
    Point3 const c = Subtract(vertices[2], origin);
    local_volume += Dot(a, Cross(Subtract(b, a), Subtract(c, a))) / 6.0;
  }
  double volume = 0.0;
  BL_MPI_REQUIRE(
      MPI_Allreduce(&local_volume, &volume, 1, MPI_DOUBLE, MPI_SUM, comm));
  std::vector<EdgeRecord> const edges = ExchangeEdges(shard.triangles);
  std::uint64_t local_edges = 0;
  int local_edge_error = 0;
  int local_convex_error = 0;
  for (std::size_t first = 0; first < edges.size();) {
    std::size_t last = first + 1;
    while (last < edges.size() && edges[first].lower == edges[last].lower &&
           edges[first].upper == edges[last].upper) {
      ++last;
    }
    ++local_edges;
    if (last - first != 2 || edges[first].forward == edges[first + 1].forward) {
      local_edge_error = 1;
    } else if (require_convexity &&
               (OutsideNeighbor(edges[first], edges[first + 1].opposite,
                                shard.vertices_are_fp32, tolerances) ||
                OutsideNeighbor(edges[first + 1], edges[first].opposite,
                                shard.vertices_are_fp32, tolerances))) {
      local_convex_error = 1;
    }
    first = last;
  }
  std::uint64_t local_vertices = CountVertices(edges);
  std::uint64_t counts[2]{local_vertices, local_edges};
  BL_MPI_REQUIRE(
      MPI_Allreduce(MPI_IN_PLACE, counts, 2, MPI_UINT64_T, MPI_SUM, comm));
  int errors[2]{local_edge_error, local_convex_error};
  BL_MPI_REQUIRE(
      MPI_Allreduce(MPI_IN_PLACE, errors, 2, MPI_INT, MPI_MAX, comm));
  if (errors[0]) {
    throw std::invalid_argument(
        "Distributed STL must be closed with consistent face orientation.");
  }
  std::int64_t const euler_characteristic =
      static_cast<std::int64_t>(counts[0]) -
      static_cast<std::int64_t>(counts[1]) + static_cast<std::int64_t>(count);
  if (errors[1] || euler_characteristic != 2) {
    throw std::invalid_argument(
        require_convexity
            ? "Surfel volume construction requires one connected convex STL "
              "solid."
            : "Nonconvex STL topology gate requires Euler characteristic 2.");
  }
  if (!(volume > 0.0)) {
    throw std::invalid_argument("Distributed STL must face outward.");
  }
  if (!require_convexity) {
    CheckConnected(edges, shard, comm);
    ValidateDistributedNonadjacentIntersections(shard, bounds);
  }
}

} // namespace

void ValidateDistributedConvexSurface(StlShard const& shard,
                                      SurfelTolerances const& tolerances) {
  ValidateDistributedSurface(shard, tolerances, true);
}

void ValidateDistributedClosedSurface(StlShard const& shard) {
  ValidateDistributedSurface(shard, {}, false);
}

} // namespace lbm3d::preprocess
