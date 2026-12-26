#include "DistributedSurfaceValidation.H"
#include "DistributedRecords.H"
#include "DistributedSurfaceIntersection.H"
#include "SurfaceIntersection.H"

#include <AMReX_PODVector.H>
#include <AMReX_ParallelDescriptor.H>
#include <AMReX_Reduce.H>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <span>
#include <stdexcept>
#include <tuple>
#include <utility>
#include <vector>

namespace lbm3d::preprocess {
namespace {

// ValidateFacets limits the entire binary STL to UINT32_MAX faces. The
// shard stays in place throughout the exchange, even for sparse binary STL IDs.
using FacetSlot = std::uint32_t;

// Each shard sends its own edges directly. The sender identifies the facet
// owner until sorting mixes records from different shards.
struct EdgeWire {
  Point3 lower;
  Point3 upper;
  FacetSlot slot;
  bool forward;
};

struct EdgeRecord {
  EdgeWire edge;
  int facet_rank;

  auto Endpoints() const { return std::tie(edge.lower, edge.upper); }
};

struct Neighbor {
  FacetSlot slot;
  int rank;
};

struct NeighborRecord {
  FacetSlot slot;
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

using NeighborReplies = OneToOneReplies<EdgeWire, NeighborRecord>;

struct EdgeExchange {
  amrex::PODVector<EdgeRecord> edges;
  RecordCounts reply_send_records;
  NeighborReplies replies;
};

EdgeExchange ExchangeEdges(std::span<SurfaceTriangle const> local_triangles,
                           RecordExchangeWorkspace& all_ranks,
                           RecordBuffers& outgoing) {
  int const ranks = amrex::ParallelDescriptor::NProcs();
  outgoing.resize(ranks);
  auto visit_edges = [&](auto visit) {
    for (FacetSlot slot = 0; slot < local_triangles.size(); ++slot) {
      auto const& vertices = local_triangles[slot].geometry.vertices;
      for (int edge = 0; edge < 3; ++edge) {
        Point3 const& from = vertices[edge];
        Point3 const& to = vertices[(edge + 1) % 3];
        EdgeWire record{};
        record.forward = from < to;
        record.lower = record.forward ? from : to;
        record.upper = record.forward ? to : from;
        record.slot = slot;
        visit(record, edge);
      }
    }
  };

  // Count by destination once. ExchangeAndCollect overwrites the same
  // counters with incoming edge counts for the reverse neighbor exchange.
  RecordCounts counts;
  counts.resize(ranks, 0, amrex::GrowthStrategy::Exact);
  {
    using Owners = std::array<int, 3>;
    if (local_triangles.size() > MaxRecordBytes / sizeof(Owners))
      throw std::length_error(
          "Distributed STL edge owners exceed host capacity.");
    amrex::PODVector<Owners> owners;
    owners.resize(local_triangles.size(), amrex::GrowthStrategy::Exact);
    visit_edges([&](EdgeWire const& record, int edge) {
      int const owner =
          static_cast<int>(HashEdge(record.lower, record.upper) % ranks);
      owners[record.slot][edge] = owner;
      ++counts[owner];
    });
    for (int peer = 0; peer < ranks; ++peer)
      ReserveRecords<EdgeWire>(outgoing[peer], counts[peer]);
    visit_edges([&](EdgeWire const& record, int edge) {
      AppendRecord(outgoing[owners[record.slot][edge]], record);
    });
  }
  // CheckTopology rejects invalid edge pairs collectively before
  // RouteNeighbors returns exactly one neighbor per original edge record.
  NeighborReplies replies(all_ranks, outgoing);
  auto edges = all_ranks.ExchangeAndCollect<EdgeWire, EdgeRecord>(
      std::move(outgoing), "Incomplete distributed STL edge record.",
      [](EdgeWire const& edge, int sender) { return EdgeRecord{edge, sender}; },
      &counts);
  std::sort(edges.begin(), edges.end(),
            [](EdgeRecord const& a, EdgeRecord const& b) {
              return a.Endpoints() < b.Endpoints();
            });
  return {std::move(edges), std::move(counts), std::move(replies)};
}

// Both local and hash-owner passes only consume the sorted unique prefix.
std::span<Point3 const> UniquePoints(amrex::PODVector<Point3>& points) {
  if (points.empty())
    return {};
  std::sort(points.begin(), points.end());
  return {points.begin(), std::unique(points.begin(), points.end())};
}

void CheckTopology(amrex::PODVector<EdgeRecord> const& edges,
                   amrex::Long facets, RecordExchangeWorkspace& all_ranks,
                   RecordBuffers& outgoing) {
  amrex::Long local_edges = 0;
  amrex::Long invalid_edge = 0;
  int const ranks = amrex::ParallelDescriptor::NProcs();
  amrex::Long vertices = 0;
  if (ranks > 1)
    outgoing.resize(ranks);
  {
    amrex::PODVector<Point3> local_points;
    // A closed manifold contributes two records per edge. Allow growth
    // for open inputs until the collective topology check rejects them.
    local_points.reserve(edges.size(), amrex::GrowthStrategy::Exact);
    for (std::size_t first = 0; first < edges.size();) {
      std::size_t last = first + 1;
      while (last < edges.size() &&
             edges[first].Endpoints() == edges[last].Endpoints()) {
        ++last;
      }
      ++local_edges;
      auto const& edge = edges[first].edge;
      if (last - first != 2 || edge.forward == edges[first + 1].edge.forward)
        invalid_edge = 1;
      local_points.push_back(edge.lower);
      local_points.push_back(edge.upper);
      first = last;
    }
    auto const unique = UniquePoints(local_points);
    if (ranks == 1) {
      // The local set is already globally unique on a single rank.
      vertices = static_cast<amrex::Long>(unique.size());
    } else {
      for (Point3 const& point : unique) {
        constexpr std::uint64_t offset = 14695981039346656037ULL;
        int const owner = static_cast<int>(HashPoint(point, offset) % ranks);
        AppendRecord(outgoing[owner], point);
      }
    }
  }
  amrex::PODVector<Point3> points;
  if (ranks > 1) {
    points = all_ranks.ExchangeAndCollect<Point3>(
        std::move(outgoing), "Incomplete distributed STL vertex record.",
        [](Point3 const& point, int) { return point; });
    vertices = static_cast<amrex::Long>(UniquePoints(points).size());
  }
  // Reduce the failure flag with the Euler counts so every rank rejects
  // malformed pairs before routing any neighbors.
  amrex::Long counts[]{vertices, local_edges, invalid_edge};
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
void RouteNeighbors(amrex::PODVector<EdgeRecord> edges,
                    RecordCounts send_records, RecordBuffers& outgoing) {
  NeighborReplies::Reserve(outgoing, send_records);
  for (std::size_t first = 0; first < edges.size(); first += 2) {
    auto const& [a, rank_a] = edges[first];
    auto const& [b, rank_b] = edges[first + 1];
    AppendRecord(outgoing[rank_a], NeighborRecord{a.slot, {b.slot, rank_b}});
    AppendRecord(outgoing[rank_b], NeighborRecord{b.slot, {a.slot, rank_a}});
  }
}

bool UniqueFacetIds(std::span<SurfaceTriangle const> faces) {
  // File shards arrive in increasing order. Only reordered input needs
  // scratch to check the same local uniqueness invariant.
  auto const unordered = std::adjacent_find(
      faces.begin(), faces.end(),
      [](auto const& a, auto const& b) { return a.id >= b.id; });
  if (unordered == faces.end())
    return true;
  amrex::PODVector<amrex::Long> ids;
  ids.resize(faces.size(), amrex::GrowthStrategy::Exact);
  std::transform(faces.begin(), faces.end(), ids.begin(),
                 [](auto const& face) { return face.id; });
  std::sort(ids.begin(), ids.end());
  return std::adjacent_find(ids.begin(), ids.end()) == ids.end();
}

void CheckConnected(RecordBuffers outgoing, NeighborReplies replies,
                    StlShard const& shard) {
  int const rank = amrex::ParallelDescriptor::MyProc();
  // Every valid facet receives exactly three neighbors. The collective
  // degree check below precedes any read of the uninitialized slots.
  auto const local_facets = shard.triangles.size();
  constexpr auto exact = amrex::GrowthStrategy::Exact;
  amrex::PODVector<std::array<Neighbor, 3>> neighbors;
  neighbors.resize(local_facets, exact);
  amrex::PODVector<unsigned char> reached;
  std::vector<int> peers;
  {
    int const ranks = amrex::ParallelDescriptor::NProcs();
    amrex::PODVector<unsigned char> degree;
    degree.resize(local_facets, 0, exact);
    int local_error = !UniqueFacetIds(shard.triangles);
    RecordCounts owners;
    try {
      owners = std::move(replies).Deliver(
          std::move(outgoing), [&](NeighborRecord const& record, int) {
            auto const slot = record.slot;
            if (slot >= degree.size() || degree[slot] == 3 ||
                record.neighbor.rank < 0 || record.neighbor.rank >= ranks) {
              local_error = 1;
            } else {
              neighbors[slot][degree[slot]++] = record.neighbor;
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
    // The completed reply counts indexed edge owners. Reuse their storage
    // for the symmetric facet graph, keeping self even on empty ranks.
    std::fill(owners.begin(), owners.end(), 0);
    owners[rank] = 1;
    for (auto const& adjacent : neighbors)
      for (auto const& neighbor : adjacent)
        owners[neighbor.rank] = 1;
    peers.reserve(std::count(owners.begin(), owners.end(), 1));
    for (int peer = 0; peer < ranks; ++peer)
      if (owners[peer])
        peers.push_back(peer);
    reached = std::move(degree);
  }
  RecordBuffers{}.swap(outgoing);
  std::fill(reached.begin(), reached.end(), 0);
  amrex::PODVector<FacetSlot> queue;
  queue.reserve(local_facets, exact);
  auto enqueue = [&](FacetSlot slot) {
    AMREX_ALWAYS_ASSERT(slot < reached.size());
    if (!reached[slot]) {
      reached[slot] = 1;
      queue.push_back(slot);
    }
  };
  for (FacetSlot slot = 0; slot < local_facets; ++slot) {
    if (shard.triangles[slot].id == 0) {
      enqueue(slot);
      break;
    }
  }
  std::size_t next = 0;
  RecordExchangeWorkspace exchange(std::move(peers));
  RecordBuffers frontier;
  for (;;) {
    // Exchange clears all peer payloads and keeps the outer capacity.
    frontier.resize(exchange.Slots());
    while (next < queue.size()) {
      for (Neighbor const& neighbor : neighbors[queue[next++]]) {
        if (neighbor.rank == rank) {
          enqueue(neighbor.slot);
        } else {
          AppendRecord(frontier[exchange.Slot(neighbor.rank)], neighbor.slot);
        }
      }
    }
    exchange.ExchangeAndVisit<FacetSlot>(
        std::move(frontier), [&](FacetSlot slot, int) { enqueue(slot); });
    // Each local facet is queued at most once. Once all facets are known,
    // expanding the last remote arrivals could only send duplicates.
    amrex::Long progress[]{static_cast<amrex::Long>(queue.size()),
                           static_cast<amrex::Long>(queue.size() - next)};
    amrex::ParallelDescriptor::ReduceLongSum(progress, 2);
    if (progress[0] == shard.triangle_count)
      return;
    if (progress[1] == 0)
      throw std::invalid_argument(
          "Distributed STL must contain one connected surface shell.");
  }
}

// Collect bounds, maximum single-facet span and validity in one local pass.
// Reduce the flag with the count before any rank uses the bounds.
std::pair<amrex::RealBox, double> ValidateFacets(StlShard const& shard) {
  constexpr amrex::Long limit = std::numeric_limits<std::uint32_t>::max();
  using amrex::ReduceOpMax;
  using amrex::ReduceOpMin;
  amrex::ReduceOps<ReduceOpMin, ReduceOpMin, ReduceOpMin, ReduceOpMax,
                   ReduceOpMax, ReduceOpMax, ReduceOpMax, ReduceOpMax>
      ops;
  amrex::ReduceData<double, double, double, double, double, double, double, int>
      data(ops);
  ops.eval(
      shard.triangles.size(), data,
      [&](std::size_t i) noexcept -> decltype(data)::Type {
        auto const& triangle = shard.triangles[i];
        if (triangle.id < 0 || triangle.id >= limit)
          return {0., 0., 0., 0., 0., 0., 0., 2};
        auto const& face = triangle.geometry;
        auto const& v = face.vertices;
        for (auto const& vertex : v)
          for (double value : vertex)
            if (!std::isfinite(value))
              return {0., 0., 0., 0., 0., 0., 0., 1};
        auto const bounds = FacetBounds(face);
        auto const normal = Cross(Subtract(v[1], v[0]), Subtract(v[2], v[0]));
        int const invalid = !(Dot(normal, normal) > 0.);
        return {bounds.lo(0), bounds.lo(1), bounds.lo(2),         bounds.hi(0),
                bounds.hi(1), bounds.hi(2), MaxFacetSpan(bounds), invalid};
      });
  auto const result = data.value();
  // Binary STL uses a 32-bit count. Even a malformed shard contributes at
  // most one more, keeping the signed sum representable for INT_MAX ranks.
  auto const local = std::min<amrex::ULong>(shard.triangles.size(), limit + 1);
  int const invalid = local ? amrex::get<7>(result) : 0;
  amrex::Long summary[]{static_cast<amrex::Long>(local), invalid == 1,
                        invalid == 2};
  amrex::ParallelDescriptor::ReduceLongSum(summary, 3);
  if (summary[2])
    throw std::invalid_argument(
        "Distributed STL facet ID outside binary STL range.");
  if (summary[1]) {
    throw std::invalid_argument(
        "Distributed STL has nonfinite vertices or degenerate triangles.");
  }
  if (summary[0] == 0 || summary[0] > limit ||
      summary[0] != shard.triangle_count) {
    throw std::invalid_argument(
        "Distributed STL facet count does not match its binary header.");
  }
  Point3 lower{amrex::get<0>(result), amrex::get<1>(result),
               amrex::get<2>(result)};
  double maxima[]{amrex::get<3>(result), amrex::get<4>(result),
                  amrex::get<5>(result), std::max(0., amrex::get<6>(result))};
  amrex::ParallelDescriptor::ReduceRealMin(lower.data(), 3);
  amrex::ParallelDescriptor::ReduceRealMax(maxima, 4);
  return {amrex::RealBox(lower.data(), maxima), maxima[3]};
}

} // namespace

amrex::RealBox ValidateDistributedClosedSurface(StlShard const& shard) {
  RecordExchangeWorkspace all_ranks;
  return ValidateDistributedClosedSurface(shard, all_ranks);
}

amrex::RealBox
ValidateDistributedClosedSurface(StlShard const& shard,
                                 RecordExchangeWorkspace& all_ranks) {
  auto [bounds, maximum_span] = ValidateFacets(shard);
  // Preserve the volume reference point even for translated shells.
  Point3 origin{};
  for (int axis = 0; axis < 3; ++axis) {
    origin[axis] = bounds.lo(axis) + 0.5 * bounds.length(axis);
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
  // The edge, vertex and neighbor exchanges clear the same outer table.
  RecordBuffers outgoing;
  auto [edges, send_records, replies] =
      ExchangeEdges(shard.triangles, all_ranks, outgoing);
  CheckTopology(edges, shard.triangle_count, all_ranks, outgoing);
  if (!(volume > 0.0))
    throw std::invalid_argument("Distributed STL must face outward.");
  RouteNeighbors(std::move(edges), std::move(send_records), outgoing);
  CheckConnected(std::move(outgoing), std::move(replies), shard);
  ValidateDistributedSurfaceIntersections(shard, bounds, maximum_span,
                                          all_ranks);
  return bounds;
}
} // namespace lbm3d::preprocess
