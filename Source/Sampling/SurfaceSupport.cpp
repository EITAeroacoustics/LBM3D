#include <ArchiveCollectives.H>
#include "SurfaceSupport.H"
#include <OwnedBoxes.H>
#include <PeerPayload.H>
#include "CentroidFit.H"
#include "OutputMask.H"
#include <PeerCounts.H>
#include <AMReX.H>
#include <AMReX_BLProfiler.H>
#include <AMReX_BoxIterator.H>
#include <AMReX_FabArrayBase.H>
#include <AMReX_ParallelDescriptor.H>
#include <AMReX_ParallelReduce.H>
#include <AMReX_PODVector.H>
#include <AMReX_RealBox.H>
#include <algorithm>
#include <climits>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <map>
#include <new>
#ifdef LBM_SUPPORT_DENSE_BINS
#include <AMReX_DenseBins.H>
#endif
#include <type_traits>
#include <utility>
#include <stdexcept>

namespace lbm3d {
namespace support {
constexpr int stencil_radius_cells = 2;
constexpr int density_ghost_cells = surface_ghost_cells;
static_assert(density_ghost_cells == stencil_radius_cells + 1);

// Four components per facet are indexed with int in the sampling kernel.
constexpr std::size_t max_patch_facets = INT_MAX / 4;

namespace {
// Native roles increase from unused to supplier, stencil and oversized.
// The local patches contain only stencils built on this rank.
constexpr unsigned char stencil_box = 2;
struct NativeLayout {
  amrex::FabArrayBase const* owners = nullptr;
  std::vector<unsigned char> needed;
  decltype(SupportLayout::patches) patches;
};

// Borrow either selection for one build without expanding the native mask.
struct LayoutView {
  std::vector<FacetProjection> const* projections = nullptr;
  decltype(SupportLayout::patches) const& patches;
  int const* runtime = nullptr;
  unsigned char const* native = nullptr;
  amrex::FabArrayBase const* owners = nullptr;

  LayoutView(SupportLayout const& layout)
      : projections(layout.projections), patches(layout.patches),
        runtime(layout.needed.data()) {}
  LayoutView(NativeLayout const& layout)
      : patches(layout.patches), native(layout.needed.data()),
        owners(layout.owners) {}

  bool Needed(int i) const { return native ? native[i] != 0 : runtime[i] != 0; }
  bool Receives(int i) const {
    return native ? native[i] == stencil_box : runtime[i] != 0;
  }
};

template <class Flag = unsigned char>
auto SelectBoxes(amrex::BoxArray const& boxes,
                 std::span<SurfelBoxData const> local_facets, bool build_tables,
                 std::string& error,
                 amrex::FabArrayBase const* owners = nullptr) {
  namespace mpi = amrex::ParallelDescriptor;
  constexpr bool runtime = std::is_same_v<Flag, int>;
  using Layout = std::conditional_t<runtime, SupportLayout, NativeLayout>;
  if (boxes.size() > INT_MAX) {
    error = "surface layout exceeds MPI box count";
    return Layout{};
  }
  // Runtime needs only membership, retaining its original int max reduction.
  constexpr Flag stencil = runtime ? 1 : stencil_box;
  constexpr Flag oversized = stencil + 1;
  Layout layout;
  if constexpr (!runtime)
    layout.owners = owners;
  int const rank = mpi::MyProc(), ranks = mpi::NProcs();
  auto& needed = layout.needed;
  needed.resize(boxes.size());
  grid::Hits scratch;
  for (auto const& box : local_facets) {
    if (box.facets.empty())
      continue;
    // Neighbors grows the active box before the selection is shared.
    if (box.facets.size() > max_patch_facets ||
        !SurfacePatchCells(boxes[box.box_id])) {
      needed[box.box_id] = oversized;
      break;
    }
    needed[box.box_id] = std::max(needed[box.box_id], stencil);
    auto& hits = build_tables ? layout.patches[box.box_id] : scratch;
    if (build_tables && !hits.empty())
      continue;
    grid::Neighbors(boxes, box.box_id, density_ghost_cells, hits);
    // With a native layout, the local receiver already knows the exact
    // supplier strips. Only remote suppliers need a reverse lookup.
    for (auto const& hit : hits) {
      if (owners && owners->DistributionMap()[hit.first] == rank)
        continue;
      needed[hit.first] = std::max(needed[hit.first], Flag{1});
    }
  }
  // Neighbors without local facets also need halos. Native archives cover
  // every box. Split the replicated layout check across ranks and reuse the
  // selection reduction so an oversized box wins over any ordinary hit.
  auto const count = static_cast<std::int64_t>(boxes.size());
  int const end = static_cast<int>(count * (rank + 1) / ranks);
  for (int id = static_cast<int>(count * rank / ranks); id < end; ++id) {
    if (!SurfacePatchCells(boxes[id])) {
      needed[id] = oversized;
      break;
    }
  }
  if constexpr (runtime)
    mpi::ReduceIntMax(needed.data(), boxes.size());
  else if (!needed.empty())
    amrex::ParallelAllReduce::Max(needed.data(), static_cast<int>(count),
                                  mpi::Communicator());
  auto const bad = std::find(needed.begin(), needed.end(), oversized);
  if (bad != needed.end()) {
    error =
        "oversized surface patch box=" + std::to_string(bad - needed.begin());
    return Layout{};
  }
  return layout;
}
} // namespace

SupportLayout NeededBoxes(amrex::BoxArray const& boxes,
                          std::vector<SurfelBoxData> const& local_facets,
                          bool build_tables) {
  std::string error;
  auto layout = SelectBoxes<int>(boxes, local_facets, build_tables, error);
  if (!error.empty())
    throw std::runtime_error("Surfel centroid reconstruction failed: " + error);
  return layout;
}

} // namespace support

namespace {
// Signed projected triangle areas integrate the exported polygon, including
// concave facets. Work relative to a local origin to avoid cancellation.
// Return twice the signed area and, when defined, the centroid.
double ProjectFacet(SurfelFacetData const& facet,
                    std::array<double, 3>& moment) noexcept {
  auto const& points = facet.vertices;
  // Non-coplanar polygons need the same fan under cyclic shifts and
  // reflection. The vertex mean is only its anchor, not the sample point.
  std::array<double, 3> origin{};
  for (auto const& point : points)
    for (int d = 0; d < 3; ++d)
      origin[d] += point[d];
  for (auto& component : origin)
    component /= static_cast<double>(points.size());
  moment = {};
  double area_sum = 0.;
  for (std::size_t i = 0; i < points.size(); ++i) {
    std::array<double, 3> a{}, b{};
    for (int d = 0; d < 3; ++d) {
      a[d] = points[i][d] - origin[d];
      b[d] = points[(i + 1) % points.size()][d] - origin[d];
    }
    double area = 0.;
    for (int d = 0; d < 3; ++d) {
      int const j = (d + 1) % 3;
      int const k = (d + 2) % 3;
      area += facet.normal[d] * (a[j] * b[k] - a[k] * b[j]);
    }
    area_sum += area;
    for (int d = 0; d < 3; ++d)
      moment[d] += area * (a[d] + b[d]);
  }
  if (!std::isfinite(area_sum) || area_sum == 0.)
    return area_sum;
  for (int d = 0; d < 3; ++d)
    moment[d] = origin[d] + moment[d] / (3. * area_sum);
  return area_sum;
}
} // namespace

static bool ValidVertexCount(std::size_t n) noexcept {
  return n >= 3 && n <= 12;
}

char const* FacetGeometryError(SurfelFacetData const& facet,
                               FacetProjection* projection) noexcept {
  if (!ValidVertexCount(facet.vertices.size()))
    return "expected 3 to 12 facet vertices";
  double norm_sq = 0.;
  for (double x : facet.normal)
    norm_sq += x * x;
  if (!(std::abs(norm_sq - 1.) < 2.e-12))
    return "invalid facet unit normal";
  for (auto const& vertex : facet.vertices)
    for (double x : vertex)
      if (!std::isfinite(x))
        return "nonfinite facet vertex";
  std::array<double, 3> center;
  double const area = 0.5 * ProjectFacet(facet, center);
  if (!std::isfinite(area) || area <= 0.)
    return "invalid facet winding or projected area";
  for (double x : center)
    if (!std::isfinite(x))
      return "nonfinite facet centroid";
  if (projection)
    *projection = {center, area};
  return nullptr;
}

std::array<double, 3> FacetCentroid(SurfelFacetData const& facet,
                                    double* area) {
  AMREX_ALWAYS_ASSERT(facet.vertices.size() >= 3);
  std::array<double, 3> moment;
  double const area_sum = ProjectFacet(facet, moment);
  AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
      std::isfinite(area_sum) && area_sum != 0.,
      "EB2 facet has zero or invalid projected area.");
  if (area)
    *area = 0.5 * area_sum;
  return moment;
}
namespace support {

namespace pd = amrex::ParallelDescriptor;
using Cell = std::array<int, 3>;
using Point = FitPoint;
void CheckRanks(std::string const& message) {
  int const owner = case_io::FirstFailure(!message.empty());
  if (owner == pd::NProcs())
    return;
  auto text = case_io::FailureMessage(owner, message);
  throw std::runtime_error("Surfel centroid reconstruction failed rank=" +
                           std::to_string(owner) + " " + text);
}

Point Difference(Point const& a, Point const& b) {
  return {a[0] - b[0], a[1] - b[1], a[2] - b[2]};
}
double Dot(Point const& a, Point const& b) {
  return a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
}
Point Cross(Point const& a, Point const& b) {
  return {a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2],
          a[0] * b[1] - a[1] * b[0]};
}
struct Triangle {
  std::uint64_t facet;
  Point a, edge1, edge2;
  bool Blocks(Point const& p, Point const& ray) const {
    auto h = Cross(ray, edge2);
    double det = Dot(edge1, h);
    constexpr double eps = 1.e-10;
    if (std::abs(det) <= 1.e-14 * std::sqrt(Dot(edge1, edge1) * Dot(h, h)))
      return false;
    auto s = Difference(p, a);
    double u = Dot(s, h) / det;
    if (u < -eps || u > 1 + eps)
      return false;
    auto q = Cross(s, edge1);
    double v = Dot(ray, q) / det;
    if (v < -eps || u + v > 1 + eps)
      return false;
    double t = Dot(edge2, q) / det;
    return t > eps && t <= 1 + eps;
  }
};
struct Obstacle {
  bool solid = false;
  std::vector<Triangle> triangles;
};
using Obstacles = std::map<Cell, Obstacle>;

// Both ends use the same needed mask. For equal halo radii, A intersects
// grow(B) iff B intersects grow(A), even for corners and unequal box sizes.
// Keep zero-count neighbors for the handshake. Only nonempty ranges send data.
struct GeometryPeer {
  amrex::PODVector<double> packet;
  std::uint64_t out = 0, in = 0;
  std::size_t offset = 0;
};
using GeometryPeers = std::map<int, GeometryPeer>;

amrex::PODVector<double> ExchangeGeometry(GeometryPeers& peers) try {
  BL_PROFILE("LBM.ExchangeSurfaceGeometry");
  auto const rank = pd::MyProc();
  constexpr auto limit =
      std::numeric_limits<std::ptrdiff_t>::max() / sizeof(double);
  amrex::Vector<pd::Message> messages;
  ExchangePeerCounts(peers.size() - peers.count(rank), 1, messages,
                     [&](auto visit) {
                       for (auto& [dest, peer] : peers)
                         visit(dest, &peer.out, &peer.in);
                     });

  std::size_t incoming = 0;
  for (auto& [dest, peer] : peers) {
    if (peer.in > limit - incoming) {
      incoming = limit + 1;
      break;
    }
    peer.offset = incoming;
    incoming += peer.in;
  }
  CheckRanks(incoming > limit ? "geometry halo receive exceeds host capacity"
                              : "");
  amrex::PODVector<double> recv;
  recv.resize(incoming, amrex::GrowthStrategy::Exact);
  ExchangePeerPayloads(recv.data(), messages, [&](auto visit) {
    for (auto const& [dest, peer] : peers)
      visit(dest, peer.packet.data(), peer.out, peer.offset, peer.in);
  });
#if defined(LBM_ENABLE_TEST_HOOKS) && LBM_ENABLE_TEST_HOOKS
  std::size_t sends = 0, receives = 0, total = 0;
  for (auto const& [dest, peer] : peers) {
    total += peer.out;
    sends += dest != rank && peer.out != 0;
    receives += dest != rank && peer.in != 0;
  }
  auto const self = peers.find(rank);
  auto const local = self == peers.end() ? 0 : self->second.packet.size();
  std::fprintf(stderr,
               "SPATIAL_EXCHANGE rank=%d neighbors=%zu sends=%zu receives=%zu "
               "sent_bytes=%zu received_bytes=%zu\n",
               rank, peers.size() - peers.count(rank), sends, receives,
               (total - local) * sizeof(double),
               (incoming - local) * sizeof(double));
#endif
  peers.clear();
  return recv;
} catch (std::bad_alloc const&) {
  amrex::Abort("Insufficient memory for distributed surface geometry.");
  throw;
}

namespace {
using Strips = std::map<int, std::vector<amrex::Box>>;
using GeometryRoutes = std::map<int, Strips>;

GeometryRoutes BuildGeometryRoutes(amrex::BoxArray const& boxes,
                                   amrex::DistributionMapping const& mapping,
                                   LayoutView const& layout,
                                   GeometryPeers& peers) {
  // Include owned boxes without facets and keep routes ordered for packing.
  GeometryRoutes routes;
  int const self = pd::MyProc();
  grid::Hits scratch;
  auto route = [&](int i) {
    if (!layout.Needed(i))
      return;
    bool const receives = layout.Receives(i);
    auto& destinations = routes[i];
    auto const cached = layout.patches.find(i);
    if (cached == layout.patches.end())
      grid::Neighbors(boxes, i, density_ghost_cells, scratch);
    auto const& hits =
        cached == layout.patches.end() ? scratch : cached->second;
    for (auto const& hit : hits) {
      int const j = hit.first;
      if (layout.owners && mapping[j] == self) {
        // The cached overlap is already clipped to the supplier j.
        // Keep the packet grouped by supplier ID, even for self.
        if (receives) {
          peers.try_emplace(self);
          routes[j][self].push_back(hit.second);
        }
        continue;
      }
      if (!layout.Needed(j))
        continue;
      // A native stencil needs geometry from every adjacent supplier.
      // Exchange counts in both directions, including the zero reply.
      // Runtime treats every needed box as a receiver.
      bool const sends = layout.Receives(j);
      if (!receives && !sends)
        continue;
      int const dest = mapping[j];
      peers.try_emplace(dest);
      if (!sends)
        continue;
      // The cached overlap is on j. Send the reciprocal strip on i.
      destinations[dest].push_back(boxes[i] &
                                   amrex::grow(boxes[j], density_ghost_cells));
    }
  };
  if (layout.owners)
    grid::ForEachOwnedBox(*layout.owners, route);
  else
    grid::ForEachOwnedBox(amrex::FabArrayBase(boxes, mapping, 1, 0), route);
  return routes;
}
} // namespace

// EB2 fine-grid aperture arrays are transient. Exchange only nonregular
// cells and the V25 polygon loops needed across this partition boundary.
// All bodies occlude rays even when only one surface was requested.
Obstacles GatherObstacles(amrex::BoxArray const& boxes,
                          amrex::DistributionMapping const& mapping,
                          OutputMask const& mask, int level,
                          std::span<SurfelBoxData const> all,
                          amrex::Geometry const& geom, LayoutView const& layout,
                          std::string& error) {
  BL_PROFILE("LBM.GatherSurfaceObstacles");
  GeometryPeers peers;
  auto routes = BuildGeometryRoutes(boxes, mapping, layout, peers);
  // Replay the same routes for sizing and filling. The mask entries
  // borrowed by a visit may cease to exist at the next block.
  auto records = [&](auto visit) {
    // Several strips may reach the same rank. Send each cell only once.
    auto send = [&](Strips const& destinations, Cell const& cell, int kind,
                    std::vector<Point> const* verts, std::uint64_t facet = 0) {
      amrex::IntVect const iv(cell);
      for (auto const& [dest, strips] : destinations) {
        if (std::none_of(strips.begin(), strips.end(),
                         [&](auto const& strip) { return strip.contains(iv); }))
          continue;
        visit(peers.at(dest), cell, kind, verts, facet);
      }
    };
    auto pack = [&](int id, Strips const& destinations,
                    std::span<OutputMask::Entry const> entries) {
      auto const valid = boxes[id];
      for (auto const& entry : entries)
        send(destinations, valid.atOffset(entry.offset).toArray(),
             entry.fraction == 0 ? -1 : 0, nullptr);
    };
    if (layout.owners) {
      // Borrow native slots in box order. Even unrouted blocks must pass the
      // same cell checks. Tile traversal need not produce sorted cell offsets.
      auto const invalid = OutputMask::VisitLocalBlocks(
          level, geom, boxes, all, [&](int id, auto entries) {
            auto const route = routes.find(id);
            if (route != routes.end())
              pack(id, route->second, entries);
          });
      AMREX_ALWAYS_ASSERT_WITH_MESSAGE(invalid.empty(), invalid);
    } else {
      for (auto const& [id, destinations] : routes)
        pack(id, destinations, mask.Entries(level, id));
    }
    for (auto const& box : all) {
      if (!layout.Needed(box.box_id) || box.facets.empty())
        continue;
      auto const route = routes.find(box.box_id);
      for (auto const& f : box.facets) {
        // Finish the exchange on all ranks before reporting a local error.
        if (route == routes.end() ||
            !boxes[box.box_id].contains(amrex::IntVect(f.surfel_cell))) {
          if (error.empty())
            error =
                Location("surface obstacle", box, f) + " invalid owner or cell";
          continue;
        }
        // Zero is a cell-mask tag on the wire. Never encode a malformed
        // polygon as a short record and leave its identity in the stream.
        if (!ValidVertexCount(f.vertices.size())) {
          if (error.empty())
            error = Location("surface obstacle", box, f) +
                    " expected 3 to 12 facet vertices";
          continue;
        }
        send(route->second, f.surfel_cell, 0, &f.vertices, f.subcell_id);
      }
    }
  };
  constexpr auto limit =
      std::numeric_limits<std::ptrdiff_t>::max() / sizeof(double);
  std::size_t words = 0;
  records([&](GeometryPeer& peer, Cell const&, int,
              std::vector<Point> const* verts, std::uint64_t) {
    // Three indices and a kind, then an optional split ID and vertex triples.
    auto const n = verts ? 6 + 3 * verts->size() : 4;
    if (words > limit || n > limit - words) {
      words = limit + 1;
      return;
    }
    words += n;
    peer.out += n;
  });
  CheckRanks(words > limit ? "geometry halo send exceeds host capacity" : "");
  for (auto& [dest, peer] : peers)
    peer.packet.reserve(peer.out, amrex::GrowthStrategy::Exact);
  records([&](GeometryPeer& peer, Cell const& cell, int kind,
              std::vector<Point> const* verts, std::uint64_t facet) {
    auto& packet = peer.packet;
    for (int i : cell)
      packet.push_back(i);
    packet.push_back(verts ? int(verts->size()) : kind);
    if (verts) {
      packet.push_back(double(facet >> 32));
      packet.push_back(double(facet & 0xffffffffULL));
      for (auto const& v : *verts)
        for (int d = 0; d < 3; ++d)
          packet.push_back((v[d] - geom.ProbLo(d)) / geom.CellSize(d) +
                           geom.Domain().smallEnd(d));
    }
  });
  for (auto const& [dest, peer] : peers)
    AMREX_ALWAYS_ASSERT(peer.packet.size() == peer.out &&
                        peer.packet.capacity() == peer.out);
  routes.clear();
  auto const recv = ExchangeGeometry(peers);
  auto const total = recv.size();
  Obstacles result;
  for (size_t i = 0; i < total;) {
    Cell key{int(recv[i]), int(recv[i + 1]), int(recv[i + 2])};
    int k = int(recv[i + 3]);
    i += 4;
    auto& cell = result[key];
    if (k <= 0) {
      cell.solid |= k < 0;
      continue;
    }
    auto facet = (std::uint64_t(recv[i]) << 32) | std::uint64_t(recv[i + 1]);
    i += 2;
    auto vertex = [&](int v) {
      auto j = i + 3 * v;
      return Point{recv[j], recv[j + 1], recv[j + 2]};
    };
    Point a{};
    for (int v = 0; v < k; ++v)
      for (int d = 0; d < 3; ++d)
        a[d] += vertex(v)[d] / k;
    for (int v = 0; v < k; ++v)
      cell.triangles.push_back({facet, a, Difference(vertex(v), a),
                                Difference(vertex((v + 1) % k), a)});
    i += 3 * k;
  }
  return result;
}

// This index borrows the completed obstacle map for a single Build call.
// Bin by the owning valid box, never by the centroid of a polygon.
struct ObstacleIndex {
  Obstacles const& cells;
#ifdef LBM_SUPPORT_DENSE_BINS
  struct Item {
    int box;
    Obstacles::value_type const* cell;
  };
  std::vector<Item> items;
  amrex::DenseBins<Item> bins;
  // Empty for direct indexing. Sparse layouts keep only occupied box IDs.
  std::vector<int> occupied;

  int Bin(int id) const {
    if (occupied.empty())
      return id;
    auto const it = std::lower_bound(occupied.begin(), occupied.end(), id);
    return it != occupied.end() && *it == id ? int(it - occupied.begin()) : -1;
  }

  ObstacleIndex(Obstacles const& obstacles, amrex::BoxArray const& boxes)
      : cells(obstacles) {
    // A single obstacle needs no additional index on the sparse path.
    bool const compact = std::size_t(boxes.size()) > cells.size();
    if (cells.empty() || cells.size() > INT_MAX || boxes.size() >= INT_MAX ||
        (compact && cells.size() == 1))
      return;
    grid::CellLookup lookup(boxes);
    items.reserve(cells.size());
    for (auto const& cell : cells) {
      int const box = lookup.Find(cell.first);
      AMREX_ALWAYS_ASSERT(box >= 0);
      items.push_back({box, &cell});
    }
    int count = int(boxes.size());
    if (compact) {
      // Adjacent cells often share an owner. Sort just the IDs, never the
      // obstacle records or the array of references used by DenseBins.
      for (auto const& item : items)
        if (occupied.empty() || occupied.back() != item.box)
          occupied.push_back(item.box);
      std::sort(occupied.begin(), occupied.end());
      occupied.erase(std::unique(occupied.begin(), occupied.end()),
                     occupied.end());
      count = int(occupied.size());
      for (auto& item : items)
        item.box = Bin(item.box);
    }
    bins.build(amrex::BinPolicy::Serial, int(items.size()), items.data(), count,
               [](Item const& item) { return item.box; });
  }
#else
  ObstacleIndex(Obstacles const& obstacles, amrex::BoxArray const&)
      : cells(obstacles) {}
#endif

  void Fill(int id, amrex::Box const& part, amrex::Box const& extent,
            std::vector<Obstacle const*>& blocks) const {
#ifdef LBM_SUPPORT_DENSE_BINS
    if (!items.empty()) {
      // Valid regular cells are clear. Outside the valid grid stays opaque.
      for (amrex::BoxIterator it(part); it.ok(); ++it)
        blocks[extent.index(it())] = nullptr;
      int const bin = Bin(id);
      if (bin < 0)
        return;
      auto const* offset = bins.offsetsPtr();
      for (int i = offset[bin]; i < offset[bin + 1]; ++i) {
        auto const& entry = *items[bins.permutationPtr()[i]].cell;
        amrex::IntVect const iv(entry.first);
        if (part.contains(iv))
          blocks[extent.index(iv)] = &entry.second;
      }
      return;
    }
#else
    (void)id;
#endif
    for (amrex::BoxIterator it(part); it.ok(); ++it) {
      auto const& iv = it();
      auto pos = cells.find({iv[0], iv[1], iv[2]});
      blocks[extent.index(iv)] = pos == cells.end() ? nullptr : &pos->second;
    }
  }
};

// Consecutive triangles of one facet, in the original hit order.
// The box alone cannot exclude hits accepted by the floating-point predicate.
struct Fan {
  amrex::RealBox bounds;
  Point axis{};
  double guard = std::numeric_limits<double>::infinity();
  std::size_t stop;

  Fan(std::vector<Triangle> const& triangles, std::size_t first,
      std::size_t last, amrex::IntVect const& iv)
      : stop(last) {
    Point low = triangles[first].a, high = low;
    double limit = 0.;
    for (auto i = first; i < last; ++i) {
      auto const& t = triangles[i];
      for (int d = 0; d < 3; ++d) {
        if (!(std::abs(t.a[d] - iv[d]) <= 2. && std::abs(t.edge1[d]) <= 1. &&
              std::abs(t.edge2[d]) <= 1.))
          return;
        double a = t.a[d], b = a + t.edge1[d], c = a + t.edge2[d];
        low[d] = std::min({low[d], a, b, c});
        high[d] = std::max({high[d], a, b, c});
      }
      auto n = Cross(t.edge1, t.edge2);
      double m = std::max({std::abs(n[0]), std::abs(n[1]), std::abs(n[2])});
      if (m <= 1.e-10)
        return;
      for (double& x : n)
        x /= m;
      if (i == first)
        axis = n;
      auto delta = Difference(n, axis);
      // |ray|_inf <= 4. Account for every normal, including nonplanar fans.
      double spread =
          std::abs(delta[0]) + std::abs(delta[1]) + std::abs(delta[2]);
      limit = std::max(limit, 4. * spread + 1.e-7 / m);
    }
    // For s = source - a, |s|_inf <= 8. Each scalar triple product in
    // Blocks has absolute error < 1e-12 (six terms <= 32, <= 6 roundings).
    // The guard ensures |det| > 9e-8. By the exact Cramer identity, an
    // accepted (u,v,t) thus has |s+t*ray-u*edge1-v*edge2|_inf < 2e-4.
    // Pad also for barycentric slack and rounding at int grid coordinates.
    for (int d = 0; d < 3; ++d) {
      low[d] -= 1.e-3;
      high[d] += 1.e-3;
    }
    bounds = amrex::RealBox(low.data(), high.data());
    guard = limit + 1.e-10;
  }
};

struct Segment {
  static constexpr double last = 1. + 1.e-8;
  Point low{}, high{}, inverse{};
  bool valid = true;
  Segment(Point const& p, Point const& ray, amrex::IntVect const& end) {
    for (int d = 0; d < 3; ++d) {
      if (!(std::abs(ray[d]) <= 4. && std::abs(p[d] - end[d]) <= 5.)) {
        valid = false;
        return;
      }
      if (std::abs(ray[d]) >= 1.e-12)
        inverse[d] = 1. / ray[d];
      double b = p[d] + last * ray[d];
      low[d] = std::min(p[d], b);
      high[d] = std::max(p[d], b);
    }
  }

  bool Excludes(Fan const& fan, Point const& p, Point const& ray) const {
    if (!(fan.guard < 13.)) // Disabled fan or a bound above any possible dot.
      return false;
    auto const& box = fan.bounds;
    for (int d = 0; d < 3; ++d)
      if (low[d] > box.hi(d) || high[d] < box.lo(d))
        return std::abs(Dot(ray, fan.axis)) > fan.guard;

    // Intersect the entire segment with the padded slabs, never the cell's
    // clipped interval. Ignoring nearly stationary axes only adds candidates.
    double enter = 0., exit = last;
    for (int d = 0; d < 3; ++d) {
      if (inverse[d] == 0.)
        continue;
      double a = (box.lo(d) - p[d]) * inverse[d];
      double b = (box.hi(d) - p[d]) * inverse[d];
      enter = std::max(enter, std::min(a, b));
      exit = std::min(exit, std::max(a, b));
    }
    return exit + 1.e-9 < enter && std::abs(Dot(ray, fan.axis)) > fan.guard;
  }
};

struct Patch {
  std::vector<std::size_t> starts;
  std::vector<Fan> fans;
  amrex::Box extent;
  std::vector<Obstacle const*> blocks;
  Obstacle missing{true, {}};
  Patch(amrex::Box const& box, int cells, grid::Hits const& parts,
        ObstacleIndex const& obstacles, bool filter = false)
      : extent(amrex::grow(box, density_ghost_cells)), blocks(cells, &missing) {
    for (auto const& [id, part] : parts)
      obstacles.Fill(id, part, extent, blocks);
#if !defined(__FAST_MATH__) && !__FINITE_MATH_ONLY__
    if (filter && std::is_same_v<amrex::Real, double> &&
        std::numeric_limits<double>::is_iec559)
      IndexFans();
#else
    (void)filter;
#endif
  }

  void IndexFans() {
    // Limit temporary storage per patch. Without an index, use Blocks directly.
    constexpr std::size_t budget = 4 * 1024 * 1024;
    if (blocks.size() + 1 > budget / sizeof(std::size_t))
      return;
    auto maxFans =
        (budget - (blocks.size() + 1) * sizeof(std::size_t)) / sizeof(Fan);
    starts.reserve(blocks.size() + 1);
    starts.push_back(0);
    std::size_t count = 0;
    for (auto cell : blocks) {
      if (cell && !cell->solid) {
        auto const& tris = cell->triangles;
        for (std::size_t i = 0; i < tris.size(); ++i)
          if ((!i || tris[i].facet != tris[i - 1].facet) && ++count > maxFans)
            return;
      }
      starts.push_back(count);
    }
    fans.reserve(count);
    for (std::size_t k = 0; k < blocks.size(); ++k) {
      if (starts[k] == starts[k + 1])
        continue;
      auto const& tris = blocks[k]->triangles;
      auto iv = extent.atOffset(k);
      for (std::size_t i = 0; i < tris.size();) {
        auto first = i++;
        while (i < tris.size() && tris[i].facet == tris[first].facet)
          ++i;
        fans.emplace_back(tris, first, i, iv);
      }
    }
  }
  bool Visible(Point const& source, Point const& direction,
               amrex::IntVect const& end, std::uint64_t origin) const {
    if (blocks[extent.index(end)])
      return false;
    Segment const segment(source, direction, end);
    amrex::IntVect lo = end, hi = end;
    for (int d = 0; d < 3; ++d) {
      int c = int(std::floor(source[d]));
      lo[d] = std::min(c, end[d]);
      hi[d] = std::max(c, end[d]);
    }
    for (amrex::BoxIterator it(amrex::Box(lo, hi)); it.ok(); ++it) {
      auto const& iv = it();
      auto cell = blocks[extent.index(iv)];
      if (!cell)
        continue;
      double enter = 0, exit = 1;
      for (int d = 0; d < 3; ++d) {
        if (direction[d] == 0)
          continue;
        double a = (iv[d] - source[d]) / direction[d],
               b = (iv[d] + 1 - source[d]) / direction[d];
        if (a > b)
          std::swap(a, b);
        enter = std::max(enter, a);
        exit = std::min(exit, b);
      }
      if (exit <= enter + 1.e-12)
        continue;
      if (cell->solid || cell->triangles.empty())
        return false;
      if (!fans.empty() && segment.valid) {
        auto k = extent.index(iv);
        std::size_t first = 0;
        for (auto j = starts[k]; j < starts[k + 1]; ++j) {
          auto const& fan = fans[j];
          if (cell->triangles[first].facet != origin &&
              !segment.Excludes(fan, source, direction))
            for (auto i = first; i < fan.stop; ++i)
              if (cell->triangles[i].Blocks(source, direction))
                return false;
          first = fan.stop;
        }
        continue;
      }
      for (auto const& tri : cell->triangles)
        // A projected centroid can sit behind its own nonplanar fan.
        if (tri.facet != origin && tri.Blocks(source, direction))
          return false;
    }
    return true;
  }
};
std::string Location(std::string const& name, SurfelBoxData const& box,
                     SurfelFacetData const& f) {
  return Location(name, box.box_id, f.subcell_id, f.surfel_cell);
}
std::string Location(std::string const& name, int box_id, std::uint64_t subcell,
                     std::array<int, 3> const& c) {
  return name + " box=" + std::to_string(box_id) +
         " subcell=" + std::to_string(subcell) + " cell=(" +
         std::to_string(c[0]) + "," + std::to_string(c[1]) + "," +
         std::to_string(c[2]) + ")";
}
struct SupportCost {
  long long expanded = 0;
  double norm = 0.;
};
template <class Offset>
void FitRows(amrex::Geometry const& geom, amrex::Box const& valid,
             SurfelBoxData const& box, Patch const& patch,
             std::string const& name, std::string& error, SupportCost& cost,
             SupportSearch search, SurfaceStencil& table,
             std::vector<Offset>& offsets, FacetProjection const* projections) {
  std::vector<Point> points;
  std::vector<double> weights;
  for (auto const& f : box.facets) {
    auto p = projections ? (projections++)->center : FacetCentroid(f);
    amrex::IntVect lo, hi;
    for (int d = 0; d < 3; ++d) {
      p[d] = (p[d] - geom.ProbLo(d)) / geom.CellSize(d) +
             geom.Domain().smallEnd(d);
      double tol = 16 * std::numeric_limits<double>::epsilon() *
                   std::max({1., std::abs(p[d]),
                             std::abs(geom.ProbLo(d)) / geom.CellSize(d)});
      if (!std::isfinite(p[d]) || !(tol < .5) ||
          p[d] < f.surfel_cell[d] - tol || p[d] > f.surfel_cell[d] + 1 + tol ||
          !valid.contains(amrex::IntVect(f.surfel_cell))) {
        error = Location(name, box, f) + " invalid centroid";
        return;
      }
      lo[d] = int(std::ceil(p[d] - tol)) - 1 - stencil_radius_cells;
      hi[d] = int(std::floor(p[d] + tol)) + stencil_radius_cells;
    }
    auto start = offsets.size();
    auto fit = [&](amrex::Box const& candidates) {
      offsets.resize(start);
      points.clear();
      for (amrex::BoxIterator it(candidates); it.ok(); ++it) {
        auto const& iv = it();
        Point delta{iv[0] + .5 - p[0], iv[1] + .5 - p[1], iv[2] + .5 - p[2]};
        if (Dot(delta, f.normal) <= 1.e-10 ||
            !patch.Visible(p, delta, iv, f.subcell_id))
          continue;
        points.push_back(delta);
        offsets.push_back(static_cast<Offset>(patch.extent.index(iv)));
      }
      return AffineWeights(points, weights);
    };
    // Retry only rank-deficient fits in the existing three-cell halo.
    // Keep the same visibility test and the original target centroid.
    bool valid_fit = fit(amrex::Box(lo, hi));
    if (!valid_fit && search == SupportSearch::VisibleThreeCellRetry) {
      auto center = amrex::IntVect(f.surfel_cell);
      valid_fit =
          fit(amrex::grow(amrex::Box(center, center), density_ghost_cells));
      if (valid_fit) {
        double norm = 0.;
        for (double value : weights)
          norm += std::abs(value);
        ++cost.expanded;
        cost.norm = std::max(cost.norm, norm);
      }
    }
    if (!valid_fit) {
      error = Location(name, box, f) +
              " insufficient visible affine support count=" +
              std::to_string(points.size());
      return;
    }
    table.weights.insert(table.weights.end(), weights.begin(), weights.end());
    table.starts.push_back(table.weights.size());
  }
}

SurfaceStencil MakeTable(amrex::Geometry const& geom,
                         amrex::BoxArray const& boxes, SurfelBoxData const& box,
                         ObstacleIndex const& geometry,
                         LayoutView const& layout, std::string const& name,
                         std::string& error, SupportCost& cost,
                         SupportSearch search,
                         FacetProjection const* projections = nullptr) {
  SurfaceStencil table;
  if (box.facets.empty())
    return table;
  auto const& valid = boxes[box.box_id];
  int const cells = SurfacePatchCells(valid);
  if (!cells || box.facets.size() > max_patch_facets) {
    error = name + " oversized surface patch box=" + std::to_string(box.box_id);
    return table;
  }
  Patch patch(valid, cells, layout.patches.at(box.box_id), geometry,
              layout.native != nullptr);
  if (layout.native) {
    table.starts.reserve(box.facets.size() + 1);
    if (NarrowSurfaceOffsets(cells))
      table.offsets.emplace<std::vector<std::uint16_t>>();
  }
  std::visit(
      [&](auto& offsets) {
        FitRows(geom, valid, box, patch, name, error, cost, search, table,
                offsets, projections);
      },
      table.offsets);
  return table;
}

namespace {
std::vector<SurfaceStencil>
BuildTables(amrex::Geometry const& geom, amrex::BoxArray const& boxes,
            amrex::DistributionMapping const& mapping, OutputMask const& mask,
            int level, std::span<SurfelBoxData const> facets,
            std::string const& label, std::span<SurfelBoxData const> all_bodies,
            SupportSearch search, LayoutView const& layout,
            std::string& error) {
  BL_PROFILE("LBM.BuildSurfaceSupport");
  std::vector<SurfaceStencil> tables;
  auto obstacles = GatherObstacles(boxes, mapping, mask, level, all_bodies,
                                   geom, layout, error);
  if (!error.empty())
    return tables;
  ObstacleIndex const index(obstacles, boxes);
#ifdef LBM_SUPPORT_DENSE_BINS
  std::fprintf(stderr,
               "SPATIAL_BINS kind=support rank=%d cells=%zu active=%d\n",
               pd::MyProc(), obstacles.size(), int(!index.items.empty()));
#endif
  SupportCost cost;
  tables.reserve(facets.size());
  std::size_t first = 0;
  for (auto const& box : facets) {
    auto const* projected = layout.projections && !box.facets.empty()
                                ? &layout.projections->at(first)
                                : nullptr;
    first += box.facets.size();
    AMREX_ALWAYS_ASSERT(!layout.projections ||
                        first <= layout.projections->size());
    tables.push_back(MakeTable(geom, boxes, box, index, layout, label, error,
                               cost, search, projected));
    if (!error.empty())
      break;
  }
  if (cost.expanded)
    std::fprintf(stderr, "FWH_EXTEND rank=%d %s radius3=%lld max_l1=%.12g\n",
                 pd::MyProc(), label.c_str(), cost.expanded, cost.norm);
  return tables;
}
} // namespace

std::vector<SurfaceStencil>
Build(amrex::Geometry const& geom, amrex::BoxArray const& boxes,
      amrex::DistributionMapping const& mapping, OutputMask const& mask,
      int level, std::vector<SurfelBoxData> const& facets,
      std::string const& label, std::vector<SurfelBoxData> const* all_bodies,
      SupportSearch search, SupportLayout const& layout, std::string& error) {
  return BuildTables(geom, boxes, mapping, mask, level, facets, label,
                     all_bodies ? *all_bodies : facets, search, layout, error);
}

namespace {
bool PrecomputeNative(amrex::Geometry const& geom, amrex::BoxArray const& boxes,
                      amrex::DistributionMapping const& mapping, int level,
                      std::span<SurfelBoxData const> facets,
                      std::vector<SurfaceStencil>& tables,
                      amrex::FabArrayBase const* owners) {
  std::string error;
  auto layout = SelectBoxes(boxes, facets, true, error, owners);
  if (!error.empty()) {
    if (pd::IOProcessor())
      std::fprintf(stderr, "Native surface output unavailable: %s\n",
                   error.c_str());
    return false;
  }
  auto const& needed = layout.needed;
  if (std::none_of(needed.begin(), needed.end(), [](auto n) { return n; }))
    return false;
  OutputMask mask;
  if (!owners)
    mask.AddLevel(level, geom, boxes, facets);
  tables =
      BuildTables(geom, boxes, mapping, mask, level, facets, "native surface",
                  facets, SupportSearch::Standard, layout, error);
  int failed = !error.empty();
  pd::ReduceIntMax(failed);
  if (failed && !error.empty())
    std::fprintf(stderr, "Native surface output unavailable: %s\n",
                 error.c_str());
  return !failed;
}
} // namespace

bool Precompute(amrex::Geometry const& geom, amrex::BoxArray const& boxes,
                amrex::DistributionMapping const& mapping, int level,
                std::span<SurfelBoxData const> facets,
                std::vector<SurfaceStencil>& tables) {
  return PrecomputeNative(geom, boxes, mapping, level, facets, tables, nullptr);
}

std::optional<NativeSupport> Precompute(amrex::Geometry const& geom, int level,
                                        NativeSupport::Facets const& facets) {
  std::optional<NativeSupport> result(std::in_place, facets);
  auto const local = grid::LocalSlots(facets);
  auto const& ids = facets.IndexArray();
  AMREX_ASSERT(std::is_sorted(ids.begin(), ids.end()));
  for (std::size_t i = 0; i < local.size(); ++i)
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
        local[i].box_id == ids[i],
        "Native surface box does not match its AMReX slot.");
  if (!PrecomputeNative(geom, facets.boxArray(), facets.DistributionMap(),
                        level, local, result->tables, &facets))
    return std::nullopt;
  return result;
}
} // namespace support
} // namespace lbm3d
