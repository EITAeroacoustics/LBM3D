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
#include <utility>
#include <vector>

namespace lbm3d::preprocess {
namespace {

struct EdgeRecord {
  Point3 lower;
  Point3 upper;
  std::uint64_t facet_id;
  int facet_rank;
  bool forward;
};

struct Neighbor {
  std::uint64_t id;
  int rank;
};

struct NeighborRecord {
  std::uint64_t facet_id;
  Neighbor neighbor;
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

template <class Record>
std::vector<Record> Collect(RecordBuffers&& outgoing, char const* incomplete) {
  auto const received = ExchangeByteChunks(std::move(outgoing));
  std::vector<Record> records;
  records.reserve(received.bytes.size() / sizeof(Record));
  received.ForEach<Record>(
      [&](Record const& record, int) { records.push_back(record); },
      incomplete);
  return records;
}

std::vector<EdgeRecord>
ExchangeEdges(std::vector<SurfaceTriangle> const& local_triangles) {
  int const ranks = amrex::ParallelDescriptor::NProcs();
  int const rank = amrex::ParallelDescriptor::MyProc();
  RecordBuffers outgoing(ranks);
  for (SurfaceTriangle const& triangle : local_triangles) {
    auto const& vertices = triangle.geometry.vertices;
    for (int edge = 0; edge < 3; ++edge) {
      Point3 const& from = vertices[edge];
      Point3 const& to = vertices[(edge + 1) % 3];
      EdgeRecord record{};
      record.forward = from < to;
      record.lower = record.forward ? from : to;
      record.upper = record.forward ? to : from;
      record.facet_id = triangle.id;
      record.facet_rank = rank;
      int const owner =
          static_cast<int>(HashEdge(record.lower, record.upper) % ranks);
      AppendRecord(outgoing[owner], record);
    }
  }
  auto edges = Collect<EdgeRecord>(std::move(outgoing),
                                   "Incomplete distributed STL edge record.");
  std::sort(edges.begin(), edges.end(),
            [](EdgeRecord const& a, EdgeRecord const& b) {
              return std::tie(a.lower, a.upper) < std::tie(b.lower, b.upper);
            });
  return edges;
}

void CheckTopology(std::vector<EdgeRecord> const& edges, std::uint64_t facets,
                   MPI_Comm comm) {
  std::uint64_t local_edges = 0;
  std::uint64_t invalid_edge = 0;
  int const ranks = amrex::ParallelDescriptor::NProcs();
  RecordBuffers outgoing(ranks);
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
      ++local_edges;
      if (last - first != 2 || edges[first].forward == edges[first + 1].forward)
        invalid_edge = 1;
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
  auto points = Collect<Point3>(std::move(outgoing),
                                "Incomplete distributed STL vertex record.");
  std::sort(points.begin(), points.end());
  auto const vertices =
      std::unique(points.begin(), points.end()) - points.begin();
  // Reduce the failure flag with the Euler counts so every rank rejects
  // malformed pairs before routing any neighbors.
  std::uint64_t counts[]{static_cast<std::uint64_t>(vertices), local_edges,
                         invalid_edge};
  BL_MPI_REQUIRE(
      MPI_Allreduce(MPI_IN_PLACE, counts, 3, MPI_UINT64_T, MPI_SUM, comm));
  if (counts[2]) {
    throw std::invalid_argument(
        "Distributed STL must be closed with consistent face orientation.");
  }
  std::int64_t const euler_characteristic =
      static_cast<std::int64_t>(counts[0]) -
      static_cast<std::int64_t>(counts[1]) + static_cast<std::int64_t>(facets);
  if (euler_characteristic != 2)
    throw std::invalid_argument(
        "STL topology requires Euler characteristic 2.");
}

// Consume the sorted edge pairs before allocating the local adjacency table.
RecordBuffers RouteNeighbors(std::vector<EdgeRecord> edges) {
  RecordBuffers outgoing(amrex::ParallelDescriptor::NProcs());
  for (std::size_t first = 0; first < edges.size(); first += 2) {
    EdgeRecord const& a = edges[first];
    EdgeRecord const& b = edges[first + 1];
    AppendRecord(outgoing[a.facet_rank],
                 NeighborRecord{a.facet_id, {b.facet_id, b.facet_rank}});
    AppendRecord(outgoing[b.facet_rank],
                 NeighborRecord{b.facet_id, {a.facet_id, a.facet_rank}});
  }
  return outgoing;
}

void CheckConnected(RecordBuffers outgoing, StlShard const& shard,
                    MPI_Comm comm) {
  int const ranks = amrex::ParallelDescriptor::NProcs();
  int const rank = amrex::ParallelDescriptor::MyProc();
  std::unordered_map<std::uint64_t, std::size_t> local_index;
  local_index.reserve(shard.triangles.size());
  for (std::size_t index = 0; index < shard.triangles.size(); ++index) {
    local_index.emplace(shard.triangles[index].id, index);
  }
  std::vector<std::array<Neighbor, 3>> neighbors(shard.triangles.size());
  {
    std::vector<unsigned char> degree(shard.triangles.size(), 0);
    int local_error = local_index.size() != shard.triangles.size();
    try {
      ExchangeByteChunks(std::move(outgoing))
          .ForEach<NeighborRecord>([&](NeighborRecord const& record, int) {
            auto const position = local_index.find(record.facet_id);
            if (position == local_index.end() ||
                degree[position->second] == 3) {
              local_error = 1;
            } else {
              neighbors[position->second][degree[position->second]++] =
                  record.neighbor;
            }
          });
    } catch (std::runtime_error const&) {
      // Propagate a truncated adjacency stream to all ranks before traversal.
      local_error = 1;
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
  }
  std::vector<unsigned char> reached(shard.triangles.size(), 0);
  std::vector<std::size_t> queue;
  if (auto const seed = local_index.find(0); seed != local_index.end()) {
    reached[seed->second] = 1;
    queue.push_back(seed->second);
  }
  auto enqueue = [&](std::uint64_t id) {
    std::size_t const index = local_index.at(id);
    if (!reached[index]) {
      reached[index] = 1;
      queue.push_back(index);
    }
  };
  std::size_t next = 0;
  for (;;) {
    RecordBuffers frontier(ranks);
    while (next < queue.size()) {
      for (Neighbor const& neighbor : neighbors[queue[next++]]) {
        if (neighbor.rank == rank) {
          enqueue(neighbor.id);
        } else {
          AppendRecord(frontier[neighbor.rank], neighbor.id);
        }
      }
    }
    ExchangeByteChunks(std::move(frontier))
        .ForEach<std::uint64_t>([&](std::uint64_t id, int) { enqueue(id); });
    // Each local facet is queued at most once. Once all facets are known,
    // expanding the last remote arrivals could only send duplicates.
    std::uint64_t progress[]{queue.size(), queue.size() - next};
    BL_MPI_REQUIRE(
        MPI_Allreduce(MPI_IN_PLACE, progress, 2, MPI_UINT64_T, MPI_SUM, comm));
    if (progress[0] == shard.triangle_count)
      return;
    if (progress[1] == 0)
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

void ValidateDistributedClosedSurface(StlShard const& shard) {
  MPI_Comm const comm = amrex::ParallelDescriptor::Communicator();
  std::uint64_t local_invalid = 0;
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
  std::uint64_t summary[]{shard.triangles.size(), local_invalid};
  BL_MPI_REQUIRE(
      MPI_Allreduce(MPI_IN_PLACE, summary, 2, MPI_UINT64_T, MPI_SUM, comm));
  if (summary[1]) {
    throw std::invalid_argument(
        "Distributed STL has nonfinite vertices or degenerate triangles.");
  }
  auto const count = summary[0];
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
  auto edges = ExchangeEdges(shard.triangles);
  CheckTopology(edges, count, comm);
  if (!(volume > 0.0))
    throw std::invalid_argument("Distributed STL must face outward.");
  CheckConnected(RouteNeighbors(std::move(edges)), shard, comm);
  ValidateDistributedSurfaceIntersections(shard, bounds);
}
} // namespace lbm3d::preprocess
