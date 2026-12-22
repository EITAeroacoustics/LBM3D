#include "DistributedSurfaceValidation.H"
#include "DistributedRecords.H"
#include "DistributedSurfaceIntersection.H"

#include <AMReX_ParallelDescriptor.H>
#include <AMReX_Reduce.H>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <set>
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
std::vector<Record> Collect(RecordExchangeWorkspace& all_ranks,
                            RecordBuffers&& outgoing, char const* incomplete) {
  std::vector<Record> records;
  all_ranks.ExchangeAndConsume(
      std::move(outgoing), [&](ReceivedByteChunks const& received) {
        records.reserve(received.bytes.size() / sizeof(Record));
        received.ForEach<Record>(
            [&](Record const& record, int) { records.push_back(record); },
            incomplete);
      });
  return records;
}

std::pair<std::vector<EdgeRecord>, RecordCounts>
ExchangeEdges(std::vector<SurfaceTriangle> const& local_triangles,
              RecordExchangeWorkspace& all_ranks) {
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
  // CheckTopology rejects invalid edge pairs collectively before
  // RouteNeighbors returns exactly one neighbor per original edge record.
  auto reply_bytes = OneToOneReplyBytes<EdgeRecord, NeighborRecord>(outgoing);
  auto edges = Collect<EdgeRecord>(all_ranks, std::move(outgoing),
                                   "Incomplete distributed STL edge record.");
  std::sort(edges.begin(), edges.end(),
            [](EdgeRecord const& a, EdgeRecord const& b) {
              return std::tie(a.lower, a.upper) < std::tie(b.lower, b.upper);
            });
  return {std::move(edges), std::move(reply_bytes)};
}

void CheckTopology(std::vector<EdgeRecord> const& edges, amrex::Long facets,
                   RecordExchangeWorkspace& all_ranks) {
  amrex::Long local_edges = 0;
  amrex::Long invalid_edge = 0;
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
  auto points = Collect<Point3>(all_ranks, std::move(outgoing),
                                "Incomplete distributed STL vertex record.");
  std::sort(points.begin(), points.end());
  auto const vertices =
      std::unique(points.begin(), points.end()) - points.begin();
  // Reduce the failure flag with the Euler counts so every rank rejects
  // malformed pairs before routing any neighbors.
  amrex::Long counts[]{static_cast<amrex::Long>(vertices), local_edges,
                       invalid_edge};
  amrex::ParallelDescriptor::ReduceLongSum(counts, 3);
  if (counts[2]) {
    throw std::invalid_argument(
        "Distributed STL must be closed with consistent face orientation.");
  }
  auto const euler_characteristic = counts[0] - counts[1] + facets;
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

void CheckConnected(RecordBuffers outgoing, RecordCounts reply_bytes,
                    StlShard const& shard) {
  int const rank = amrex::ParallelDescriptor::MyProc();
  std::unordered_map<std::uint64_t, std::size_t> local_index;
  local_index.reserve(shard.triangles.size());
  for (std::size_t index = 0; index < shard.triangles.size(); ++index) {
    local_index.emplace(shard.triangles[index].id, index);
  }
  std::vector<std::array<Neighbor, 3>> neighbors(shard.triangles.size());
  std::vector<int> peers;
  {
    // RouteNeighbors emits both directions of every edge. The facet owners
    // form a symmetric graph even when only one side has work this round.
    // Keep self on empty ranks so all ranks advance the same exchange tags.
    std::set<int> owners{rank};
    std::vector<unsigned char> degree(shard.triangles.size(), 0);
    int local_error = local_index.size() != shard.triangles.size();
    try {
      ExchangeByteChunks(std::move(outgoing), std::move(reply_bytes))
          .ForEach<NeighborRecord>([&](NeighborRecord const& record, int) {
            auto const position = local_index.find(record.facet_id);
            if (position == local_index.end() ||
                degree[position->second] == 3) {
              local_error = 1;
            } else {
              neighbors[position->second][degree[position->second]++] =
                  record.neighbor;
              if (record.neighbor.rank != rank)
                owners.insert(record.neighbor.rank);
            }
          });
    } catch (std::runtime_error const&) {
      // Propagate a truncated adjacency stream to all ranks before traversal.
      local_error = 1;
    }
    for (unsigned char count : degree) {
      local_error |= count != 3;
    }
    amrex::ParallelDescriptor::ReduceIntMax(local_error);
    if (local_error) {
      throw std::invalid_argument(
          "Distributed STL facet adjacency is incomplete or duplicated.");
    }
    peers.assign(owners.begin(), owners.end());
  }
  // Drop the all-rank buffer slots before allocating the traversal workspace.
  RecordBuffers{}.swap(outgoing);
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
  RecordExchangeWorkspace exchange(std::move(peers));
  RecordBuffers frontier;
  for (;;) {
    // Exchange clears all peer payloads and keeps the outer capacity.
    frontier.resize(exchange.Slots());
    while (next < queue.size()) {
      for (Neighbor const& neighbor : neighbors[queue[next++]]) {
        if (neighbor.rank == rank) {
          enqueue(neighbor.id);
        } else {
          AppendRecord(frontier[exchange.Slot(neighbor.rank)], neighbor.id);
        }
      }
    }
    exchange.ExchangeAndVisit<std::uint64_t>(
        std::move(frontier), [&](std::uint64_t id, int) { enqueue(id); });
    // Each local facet is queued at most once. Once all facets are known,
    // expanding the last remote arrivals could only send duplicates.
    amrex::Long progress[]{static_cast<amrex::Long>(queue.size()),
                           static_cast<amrex::Long>(queue.size() - next)};
    amrex::ParallelDescriptor::ReduceLongSum(progress, 2);
    if (static_cast<std::uint64_t>(progress[0]) == shard.triangle_count)
      return;
    if (progress[1] == 0)
      throw std::invalid_argument(
          "Distributed STL must contain one connected surface shell.");
  }
}

// Collect bounds, maximum single-facet span and validity in one local pass.
// Reduce the flag with the count before any rank uses the bounds.
std::pair<SurfaceBounds, double> ValidateFacets(StlShard const& shard) {
  using amrex::ReduceOpMax;
  using amrex::ReduceOpMin;
  amrex::ReduceOps<ReduceOpMin, ReduceOpMin, ReduceOpMin, ReduceOpMax,
                   ReduceOpMax, ReduceOpMax, ReduceOpMax, ReduceOpMax>
      ops;
  amrex::ReduceData<double, double, double, double, double, double, double, int>
      data(ops);
  ops.eval(shard.triangles.size(), data,
           [&](std::size_t i) noexcept -> decltype(data)::Type {
             auto const& v = shard.triangles[i].geometry.vertices;
             Point3 lo = v[0], hi = v[0];
             for (auto const& vertex : v) {
               for (int d = 0; d < 3; ++d) {
                 if (!std::isfinite(vertex[d]))
                   return {0., 0., 0., 0., 0., 0., 0., 1};
                 lo[d] = std::min(lo[d], vertex[d]);
                 hi[d] = std::max(hi[d], vertex[d]);
               }
             }
             auto const normal =
                 Cross(Subtract(v[1], v[0]), Subtract(v[2], v[0]));
             int const invalid = !(Dot(normal, normal) > 0.);
             double const span =
                 std::max({hi[0] - lo[0], hi[1] - lo[1], hi[2] - lo[2]});
             return {lo[0], lo[1], lo[2], hi[0], hi[1], hi[2], span, invalid};
           });
  auto const result = data.value();
  // Binary STL uses a 32-bit count. Even a malformed shard contributes at
  // most one more, keeping the signed sum representable for INT_MAX ranks.
  constexpr amrex::Long limit = std::numeric_limits<std::uint32_t>::max();
  auto const local = std::min<std::uint64_t>(shard.triangles.size(), limit + 1);
  amrex::Long summary[]{static_cast<amrex::Long>(local),
                        local ? amrex::get<7>(result) : 0};
  amrex::ParallelDescriptor::ReduceLongSum(summary, 2);
  if (summary[1]) {
    throw std::invalid_argument(
        "Distributed STL has nonfinite vertices or degenerate triangles.");
  }
  if (summary[0] == 0 || summary[0] > limit ||
      static_cast<std::uint64_t>(summary[0]) != shard.triangle_count) {
    throw std::invalid_argument(
        "Distributed STL facet count does not match its binary header.");
  }
  Point3 lower{amrex::get<0>(result), amrex::get<1>(result),
               amrex::get<2>(result)};
  double maxima[]{amrex::get<3>(result), amrex::get<4>(result),
                  amrex::get<5>(result), std::max(0., amrex::get<6>(result))};
  amrex::ParallelDescriptor::ReduceRealMin(lower.data(), 3);
  amrex::ParallelDescriptor::ReduceRealMax(maxima, 4);
  return {SurfaceBounds{lower, {maxima[0], maxima[1], maxima[2]}}, maxima[3]};
}

} // namespace

SurfaceBounds ValidateDistributedClosedSurface(StlShard const& shard) {
  RecordExchangeWorkspace all_ranks;
  return ValidateDistributedClosedSurface(shard, all_ranks);
}

SurfaceBounds
ValidateDistributedClosedSurface(StlShard const& shard,
                                 RecordExchangeWorkspace& all_ranks) {
  auto [bounds, maximum_span] = ValidateFacets(shard);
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
  double volume = local_volume;
  amrex::ParallelDescriptor::ReduceRealSum(volume);
  auto [edges, reply_bytes] = ExchangeEdges(shard.triangles, all_ranks);
  CheckTopology(edges, static_cast<amrex::Long>(shard.triangle_count),
                all_ranks);
  if (!(volume > 0.0))
    throw std::invalid_argument("Distributed STL must face outward.");
  CheckConnected(RouteNeighbors(std::move(edges)), std::move(reply_bytes),
                 shard);
  ValidateDistributedSurfaceIntersections(shard, bounds, maximum_span,
                                          all_ranks);
  return bounds;
}
} // namespace lbm3d::preprocess
