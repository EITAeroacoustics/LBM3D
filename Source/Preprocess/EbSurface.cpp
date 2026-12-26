#include "EbSurface.H"
#include "DistributedRecords.H"
#include "DistributedSurfaceValidation.H"
#include "EbGuards.H"
#include "GridOwners.H"
#include "SurfaceIntersection.H"
#include <GridQuery.H>
#include "CapacityLimits.H"

#include <AMReX_BLassert.H>
#include <AMReX_BoxIterator.H>
#include <AMReX_GpuLaunch.H>
#include <AMReX_Loop.H>
#include <AMReX_PODVector.H>
#include <AMReX_ParallelDescriptor.H>

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <limits>
#include <span>
#include <sstream>
#include <stdexcept>
#include <utility>

namespace lbm3d::preprocess {
namespace {
using namespace amrex;
using Key = EbSurface::Key;
struct Crossing {
  Key line;
  int change;
  double coordinate;
};
// Once routed, the map owns the line key for all its hits.
struct LineHit {
  double coordinate;
  int change;
};
struct LineSpan {
  Key line;
  int probe_rank; // Use the alignment gap before the two doubles.
  EbSpan span;
};

// Keep cyclic coordinates in the line key for sampling and reconstruction.
std::array<int, 2> TransverseAxes(int axis) noexcept {
  return {(axis + 1) % 3, (axis + 2) % 3};
}

Key Line(IntVect const& node, int axis) {
  auto const [u, v] = TransverseAxes(axis);
  return {axis, node[u], node[v]};
}

IntVect LineNode(Key const& line, double coordinate) {
  auto const [u, v] = TransverseAxes(line[0]);
  IntVect node;
  node[line[0]] = int(std::floor(coordinate));
  node[u] = line[1];
  node[v] = line[2];
  return node;
}

std::span<EbSpan const> FindLine(EbSurface const& surface, Key const& key) {
  auto const found = surface.lines.find(key);
  if (found == surface.lines.end())
    return {};
  return found->second;
}

// Winding produces disjoint spans, including point contacts. Joined
// bodies have disjoint supports, so both endpoints remain ordered.
std::span<EbSpan const> SpansFrom(std::span<EbSpan const> spans, int lo) {
  auto first =
      std::lower_bound(spans.begin(), spans.end(), lo,
                       [](EbSpan const& s, int x) { return s.upper < x; });
  return {first, spans.end()};
}

std::span<EbSpan const> Overlaps(EbSurface const& surface, Key const& key,
                                 int lo, int hi) {
  auto const spans = SpansFrom(FindLine(surface, key), lo);
  auto last = spans.begin();
  while (last != spans.end() && last->lower <= hi)
    ++last;
  return {spans.begin(), last};
}

// The coordinate is inside this closed span. A contact on any axis
// marks the wall; only x-lines classify the interior.
int SpanSign(EbSpan const& span, int axis, int coordinate) {
  if (coordinate == span.lower || coordinate == span.upper)
    return 0;
  return axis == 0 ? 1 : -1;
}

// The caller clips nodes to the surface bounds. Wall probes and EB2 box
// classification reuse x spans. An x miss still needs both contact tests.
int NodeSign(EbSurface const& surface, IntVect const& node,
             EbXLineCursor* cursor = nullptr) {
  if (cursor) {
    int const sign = cursor->XSign(node);
    if (sign >= 0)
      return sign;
  }
  for (int axis = cursor ? 1 : 0; axis < 3; ++axis) {
    for (auto const& span :
         Overlaps(surface, Line(node, axis), node[axis], node[axis])) {
      int const sign = SpanSign(span, axis, node[axis]);
      if (sign >= 0)
        return sign;
    }
  }
  return -1;
}

enum class NodeQuery { BoxType, WallProbe };

struct NodePhases {
  bool fluid, solid;
  bool Mixed() const { return fluid && solid; }
};

NodePhases InspectNodes(EbShop const& shop, Box const& nodes, NodeQuery query) {
  auto const& surface = *shop.surface;
  auto const [inside, outside] = surface.ClipNodes(nodes);
  if (!inside.ok())
    return {true, false};
  // Exterior nodes are fluid. EB2 counts contacts as covered, but a wall
  // probe needs a strictly interior node as well as a fluid node.
  NodePhases phases{outside, false};
  EbXLineCursor cursor(surface);
  for (BoxIterator it(inside); it.ok(); ++it) {
    int const sign =
        shop.signs ? shop.Sign(it()) : NodeSign(surface, it(), &cursor);
    phases.fluid |= sign < 0;
    phases.solid |= query == NodeQuery::BoxType ? sign >= 0 : sign > 0;
    if (phases.Mixed())
      break;
  }
  return phases;
}

[[noreturn]] void Unresolved(Key const& key, double position,
                             char const* reason) {
  std::ostringstream out;
  out << "EB2 " << reason << " on axis " << key[0] << " at " << position
      << " transverse nodes (" << key[1] << "," << key[2]
      << "); refine the geometry grid.";
  throw std::invalid_argument(out.str());
}

// Sample grid lines, never a triangle-cell volume. Evaluate a shared edge
// from its canonical endpoint, reversing the sign for the other orientation.
// The half-open projection assigns a diagonal to just one incident facet.
void SampleAxis(Triangle const& triangle, int axis, IntVect const& lo,
                IntVect const& hi, RecordBuffers& send) {
  auto const [u, v] = TransverseAxes(axis);
  auto const& points = triangle.vertices;
  auto edge = [&](Point3 const& a, Point3 const& b, double x, double y) {
    bool const reverse = b < a;
    auto const& first = reverse ? b : a;
    auto const& last = reverse ? a : b;
    double const area = (last[u] - first[u]) * (y - first[v]) -
                        (last[v] - first[v]) * (x - first[u]);
    return reverse ? -area : area;
  };
  double const area = edge(points[0], points[1], points[2][u], points[2][v]);
  if (area == 0.)
    return;
  int const sign = area > 0 ? 1 : -1;
  // The first AMReX coordinate advances fastest. Keep v inside u so
  // each sender visits lines in the original order, even on shared edges.
  Box const projection(IntVect(lo[v], lo[u], 0), IntVect(hi[v], hi[u], 0));
  if (!projection.ok())
    return;
  for (BoxIterator it(projection); it.ok(); ++it) {
    int const i = it()[1], j = it()[0];
    bool inside = true, owned = true;
    double weight = 0., moment = 0.;
    for (int k = 0; k < 3; ++k) {
      auto const& a = points[(k + 1) % 3];
      auto const& b = points[(k + 2) % 3];
      double const value = sign * edge(a, b, i, j);
      if (value < 0.) {
        inside = false;
        break;
      }
      if (value == 0.) {
        double const dy = sign * (b[v] - a[v]), dx = sign * (b[u] - a[u]);
        if (dy < 0 || (dy == 0 && dx < 0))
          owned = false;
      }
      weight += value;
      moment += value * (points[k][axis] - points[0][axis]);
    }
    if (!inside || weight <= 0)
      continue;
    double position = points[0][axis] + moment / weight;
    double const nearest = std::round(position);
    if (std::abs(position - nearest) <=
        32 * std::numeric_limits<double>::epsilon() *
            std::max(1., std::abs(position))) {
      position = nearest;
    } else if (!owned) {
      continue;
    }
    std::size_t const owner =
        (std::uint64_t(i) * 73856093u ^ std::uint64_t(j) * 19349663u ^
         std::uint64_t(axis) * 83492791u) %
        send.size();
    AppendRecord(send[owner],
                 Crossing{{axis, i, j}, owned ? -sign : 0, position});
  }
}

void Sample(Triangle const& triangle, RecordBuffers& send) {
  // Round each lattice interval once. An empty axial interval does not
  // exclude crossings in its transverse projection.
  auto const bounds = FacetBounds(triangle);
  IntVect lo, hi;
  for (int d = 0; d < 3; ++d) {
    lo[d] = int(std::ceil(bounds.lo(d)));
    hi[d] = int(std::floor(bounds.hi(d)));
  }
  for (int axis = 0; axis < 3; ++axis)
    SampleAxis(triangle, axis, lo, hi, send);
}

template <class Visit>
void Route(Key const& line, Box const& fine_cells, grid::Hits const& fine_hits,
           AmrMesh const& mesh, EbLevelScale scale, GridOwners& owners,
           Visit visit) {
  int const finest = mesh.finestLevel();
  for (int level = 0; level < finest; ++level, scale = scale.Finer()) {
    // Line coordinates stay on the EB lattice for the center test.
    if (line[0] != 0 || !scale.IsCenter(line[1]) || !scale.IsCenter(line[2]))
      continue;
    auto const cells = scale.FromFinest(fine_cells);
    owners.ForEach(mesh.boxArray(level), mesh.DistributionMap(level), cells, 1,
                   visit);
  }
  // Parent queries use separate scratch. Preserve coarse-to-fine rank order.
  auto const& mapping = mesh.DistributionMap(finest);
  for (auto const& hit : fine_hits)
    visit(mapping[hit.first]);
}
} // namespace

namespace {
void Translate(StlShard& shard, Point3 const& translation) {
  auto* triangles = shard.triangles.data();
  amrex::ParallelFor(shard.triangles.size(), [=](std::size_t i) noexcept {
    for (auto& point : triangles[i].geometry.vertices)
      for (int d = 0; d < 3; ++d)
        point[d] += translation[d];
  });
}

// ReadBinaryStlShard widens binary32 coordinates exactly. Compare their
// original bits in file order, including signed zeros, before any arithmetic.
std::array<std::uint32_t, 9> VertexBits(Triangle const& triangle) {
  std::array<std::uint32_t, 9> bits;
  int i = 0;
  for (auto const& point : triangle.vertices)
    for (double value : point)
      bits[i++] = std::bit_cast<std::uint32_t>(static_cast<float>(value));
  return bits;
}

} // namespace

amrex::RealBox EbValidationCache::TranslateAndValidate(
    std::size_t slot, EbSurfaceInput const& input, StlShard& shard,
    RecordExchangeWorkspace& all_ranks) {
  auto& saved = files_.at(slot);
  auto const count = shard.triangles.size();
  // Every accepted STL has a positive global count, even on empty ranks.
  if (saved.total != 0) {
    int match = saved.complete && saved.total == shard.triangle_count &&
                saved.input.path == input.path &&
                saved.input.body == input.body &&
                saved.vertices.size() == count;
    for (int d = 0; match && d < 3; ++d)
      match = std::bit_cast<std::uint64_t>(saved.input.translation[d]) ==
              std::bit_cast<std::uint64_t>(input.translation[d]);
    for (std::size_t i = 0; match && i < count; ++i) {
      auto const& face = shard.triangles[i];
      match = face.id == saved.first + static_cast<amrex::Long>(i) &&
              saved.vertices[i] == VertexBits(face.geometry);
    }
    saved.complete = false;
    saved.vertices = amrex::PODVector<Vertices>{};
    // A shard can change or exhaust its budget on just one rank. All
    // ranks must enter the same validation collectives on a miss.
    ParallelDescriptor::ReduceIntMin(match);
    Translate(shard, input.translation);
    if (match)
      return saved.bounds;
    return ValidateDistributedClosedSurface(shard, all_ranks);
  }

  // A caller can supply an unvalidated shard. Bound the base before
  // checking consecutive IDs, then report malformed IDs collectively below.
  auto const first = count ? shard.triangles.front().id : 0;
  if (count <= remaining_ && first >= 0 &&
      first < std::numeric_limits<std::uint32_t>::max()) {
    saved.input = input;
    saved.first = first;
    saved.complete = true;
    saved.vertices.resize(count, amrex::GrowthStrategy::Exact);
    for (std::size_t i = 0; i < count; ++i) {
      auto const& face = shard.triangles[i];
      saved.complete &= face.id == saved.first + static_cast<amrex::Long>(i);
      saved.vertices[i] = VertexBits(face.geometry);
    }
    remaining_ -= count;
  }
  Translate(shard, input.translation);
  saved.bounds = ValidateDistributedClosedSurface(shard, all_ranks);
  saved.total = shard.triangle_count;
  return saved.bounds;
}

namespace {
// Physical coordinates and collective bounds are independent of the
// AMReX layout. The caller may consume this shard in lattice coordinates.
struct ValidatedStl {
  StlShard shard;
  amrex::RealBox bounds;
};

ValidatedStl ReadValidatedStl(EbSurfaceInput const& input,
                              std::optional<std::uint64_t> expected,
                              RecordExchangeWorkspace& all_ranks,
                              EbValidationCache* reuse, std::size_t slot) {
  auto shard =
      ReadBinaryStlShard(input.path, ParallelDescriptor::Communicator());
  if (expected && !std::cmp_equal(*expected, shard.triangle_count)) {
    throw std::invalid_argument("STL triangle count differs from expected " +
                                std::to_string(*expected));
  }
  if (reuse) {
    auto const bounds =
        reuse->TranslateAndValidate(slot, input, shard, all_ranks);
    return {std::move(shard), bounds};
  }
  Translate(shard, input.translation);
  auto const bounds = ValidateDistributedClosedSurface(shard, all_ranks);
  return {std::move(shard), bounds};
}

EbSurface PrepareFile(EbSurfaceInput const& input,
                      std::optional<std::uint64_t> expected,
                      AmrMesh const& mesh, int subdivisions,
                      EbGuardFlags* guards, RecordExchangeWorkspace& all_ranks,
                      EbValidationCache* reuse, std::size_t slot) {
  int const finest = mesh.finestLevel();
  if (finest < 1)
    throw std::invalid_argument("EB2 requires refinement.");
  auto const& base = mesh.Geom(0);
  EbLevelScale const scale(base.Domain(), finest, subdivisions);
  auto lattice_coordinate = [&](double x, int d) {
    return (x - base.ProbLo(d)) * scale.SubcellsPerCell() / base.CellSize(d);
  };
  auto const& fine_boxes = mesh.boxArray(finest);
  auto const& fine_mapping = mesh.DistributionMap(finest);
  EbGuards protection(fine_boxes, guards);
  auto [shard, bounds] =
      ReadValidatedStl(input, expected, all_ranks, reuse, slot);
  EbSurface result;
  result.subdivisions = subdivisions;
  result.triangles = shard.triangle_count;
  IntVect lo, hi;
  for (int d = 0; d < 3; ++d) {
    if (std::abs(base.CellSize(d) - base.CellSize(0)) >
        64 * std::numeric_limits<double>::epsilon() * base.CellSize(0))
      throw std::invalid_argument("EB2 transport requires cubic cells.");
    if (bounds.lo(d) <= base.ProbLo(d) + base.CellSize(d) ||
        bounds.hi(d) >= base.ProbHi(d) - base.CellSize(d)) {
      throw std::invalid_argument("EB2 requires addressable lattice "
                                  "coordinates and one L0 cell of clearance.");
    }
    auto project = [&](double x) {
      double const index = lattice_coordinate(x, d);
      if (!std::isfinite(index) || index < 0 ||
          index > std::numeric_limits<int>::max())
        throw std::invalid_argument("EB2 surface projection out of range.");
      return int(std::floor(index));
    };
    lo[d] = project(bounds.lo(d));
    hi[d] = project(bounds.hi(d));
  }
  result.bounds = Box(lo, hi);
  // Exchange clears the slots after each phase. Reuse only the outer
  // capacity for crossings, routed spans and wall probes.
  RecordBuffers sends(all_ranks.Slots());
  for (auto& face : shard.triangles) {
    for (auto& point : face.geometry.vertices) {
      for (int d = 0; d < 3; ++d)
        point[d] = lattice_coordinate(point[d], d);
    }
    Sample(face.geometry, sends);
  }
  std::map<Key, std::vector<LineHit>> lines;
  all_ranks.ExchangeAndVisit<Crossing>(
      std::move(sends), [&](Crossing const& item, int) {
        lines[item.line].push_back({item.coordinate, item.change});
      });
  sends.resize(all_ranks.Slots());
  GridOwners owners;
  PODVector<std::size_t> last_span;
  last_span.resize(sends.size(), 0, GrowthStrategy::Exact);
  std::size_t span_id = 0;
  for (auto& [line, hits] : lines) {
    std::sort(hits.begin(), hits.end(), [](auto const& a, auto const& b) {
      return a.coordinate < b.coordinate;
    });
    auto emit = [&](EbSpan span) {
      // The closed interval includes the high-side cell at an exact boundary.
      Box const interval(LineNode(line, span.lower),
                         LineNode(line, span.upper));
      auto const cells = amrex::coarsen(interval, subdivisions);
      // The finest routing halo encloses both endpoint guards. Reuse the
      // same AMReX intersections for coverage, protection and routing.
      constexpr int finest_radius = 6 + 1;
      static_assert(finest_radius >= eb_guard_radius);
      auto const& fine_hits = protection.Overlaps(grow(cells, finest_radius));
      int const lower_box = protection.CoveredBox(cells.smallEnd(), fine_hits);
      if (lower_box < 0)
        Unresolved(line, span.lower, "edge crossing outside finest guard");
      if (cells.bigEnd() != cells.smallEnd() &&
          protection.CoveredBox(cells.bigEnd(), fine_hits) < 0)
        Unresolved(line, span.upper, "edge crossing outside finest guard");
      // A chord between node planes needs a wall probe. The finest halo
      // already reaches the owner of its checked lower endpoint.
      int const probe_rank =
          span.lower != span.upper && std::ceil(span.lower) > span.upper
              ? fine_mapping[lower_box]
              : -1;
      // One receive buffer holds all crossings. Each span consumes at least
      // one record, so its ID cannot wrap before the buffer's byte count.
      ++span_id;
      auto send_once = [&](int rank) {
        if (last_span[rank] != span_id) {
          last_span[rank] = span_id;
          AppendRecord(sends[rank], LineSpan{line, probe_rank, span});
        }
      };
      Route(line, cells, fine_hits, mesh, scale, owners, send_once);
    };
    int winding = 0;
    double start = 0., last = -1.;
    for (std::size_t index = 0; index < hits.size();) {
      double const point = hits[index].coordinate;
      int delta = 0;
      do {
        delta += hits[index++].change;
      } while (index < hits.size() &&
               std::abs(hits[index].coordinate - point) <=
                   64 * std::numeric_limits<double>::epsilon() *
                       std::max(1., std::abs(point)));
      if (delta == 0) {
        if (!winding && point == std::floor(point))
          emit({point, point});
        continue;
      }
      winding += delta;
      if (winding == 1) {
        if (last >= 0 && std::floor(last) + 1 >= point)
          Unresolved(line, point, "unresolved fluid gap");
        start = point;
      } else if (winding == 0) {
        // Isolated grazing chords can miss all nodes. Test their transverse
        // neighborhood after routing, together with the input face samples.
        emit({start, point});
        last = point;
      } else {
        Unresolved(line, point, "inconsistent oriented crossings");
      }
    }
    if (winding != 0)
      Unresolved(line, start, "unpaired edge crossing");
  }
  // Packed spans own their endpoints. Release crossings before receiving
  // the local intervals and building the probe buffers.
  lines.clear();
  last_span = PODVector<std::size_t>{};
  {
    int const self = ParallelDescriptor::MyProc();
    PODVector<std::array<int, 4>> probes;
    // Each line has one sender. Spans on that line arrive in sweep order.
    all_ranks.ExchangeAndVisit<LineSpan>(
        std::move(sends), [&](LineSpan const& item, int) {
          auto& spans = result.lines[item.line];
          AMREX_ASSERT(spans.empty() || spans.back().upper <= item.span.lower);
          spans.push_back(item.span);
          if (item.probe_rank == self) {
            auto const& [axis, u, v] = item.line;
            probes.push_back({axis, u, v, int(std::floor(item.span.lower))});
          }
        });
    // Restore line-key and axial order across senders so the first rejected
    // probe is unchanged. Equal keys and coordinates denote the same node.
    sends.resize(all_ranks.Slots());
    std::sort(probes.begin(), probes.end());
    for (auto const& [axis, u, v, coordinate] : probes) {
      auto const node = LineNode({axis, u, v}, coordinate);
      AppendRecord(sends[self], std::array<int, 3>{node[0], node[1], node[2]});
    }
  }
  // Repeated vertices and centers at the same EB node have the same guard
  // and owner. A prime slot count avoids power-of-two lattice strides.
  // Compare full indices so collisions only repeat checks, in input order.
  auto const lattice = refine(base.Domain(), scale.SubcellsPerCell());
  std::array<Long, 4093> recent;
  recent.fill(-1);
  auto repeated = [&](IntVect const& node) {
    auto const index = lattice.index(node);
    auto& last = recent[index % recent.size()];
    if (last == index)
      return true;
    last = index;
    return false;
  };
  for (auto const& face : shard.triangles) {
    auto const& points = face.geometry.vertices;
    Point3 center{};
    for (int d = 0; d < 3; ++d)
      center[d] = (points[0][d] + points[1][d] + points[2][d]) / 3.;
    for (auto const& point : {points[0], points[1], points[2], center}) {
      IntVect node;
      for (int d = 0; d < 3; ++d)
        node[d] = int(std::floor(point[d]));
      if (repeated(node))
        continue;
      auto const cell = amrex::coarsen(node, subdivisions);
      int const id = protection.CoveredBox(cell);
      if (id < 0)
        Unresolved(Line(node, 0), node[0], "surface outside finest guard");
      AppendRecord(sends[fine_mapping[id]],
                   std::array<int, 3>{node[0], node[1], node[2]});
    }
  }
  // Each owner must check its first copy, including local and grazing probes.
  recent.fill(-1);
  EbShop const probe{&result};
  all_ranks.ExchangeAndVisit<std::array<int, 3>>(
      std::move(sends), [&](auto const& coords, int) {
        IntVect node(coords);
        if (repeated(node))
          return;
        // Probe the corner nodes of the cell and its one-cell neighborhood.
        auto const nodes = surroundingNodes(grow(Box(node, node), 1));
        if (!InspectNodes(probe, nodes, NodeQuery::WallProbe).Mixed())
          Unresolved(Line(node, 0), node[0], "unresolved wall or gap");
      });
  return result;
}

} // namespace

EbSurface PrepareEbSurface(std::span<EbSurfaceInput const> inputs,
                           std::optional<std::uint64_t> expected,
                           AmrMesh const& mesh, int subdivisions,
                           EbGuardFlags* guards,
                           std::vector<BodyRegion>& bodies,
                           EbValidationCache* reuse) {
  // Only exchange storage is shared across files. Each body has its own
  // validation slot, facet IDs, ray pairing and freshly discovered counts.
  RecordExchangeWorkspace all_ranks;
  bodies.clear();
  if (inputs.size() == 1 && !inputs.front().body)
    return PrepareFile(inputs.front(), expected, mesh, subdivisions, guards,
                       all_ranks, reuse, 0);

  AMREX_ALWAYS_ASSERT(!inputs.empty());
  bodies.reserve(inputs.size());
  EbSurface joined;
  for (auto const& input : inputs) {
    AMREX_ALWAYS_ASSERT(input.body.has_value());
    auto part = PrepareFile(input, std::nullopt, mesh, subdivisions, guards,
                            all_ranks, reuse, bodies.size());
    auto const support =
        EbGuardRegion(amrex::coarsen(part.bounds, subdivisions));
    bodies.push_back({*input.body, support});
    if (bodies.size() == 1) {
      joined = std::move(part);
      continue;
    }
    joined.bounds.minBox(part.bounds);
    joined.triangles += part.triangles;
    // Transfer unique lines with their span storage. Only lines shared by
    // several bodies remain in part, each already ordered by lower endpoint.
    joined.lines.merge(part.lines);
    for (auto const& [key, spans] : part.lines) {
      auto& dst = joined.lines.at(key);
      // Only emitted spans create a line. Disjoint supports normally place
      // one whole range before the other, with no merge scratch needed.
      if (spans.back().lower <= dst.front().lower) {
        dst.insert(dst.begin(), spans.begin(), spans.end());
      } else {
        bool const interleaved = spans.front().lower < dst.back().lower;
        auto const middle = dst.insert(dst.end(), spans.begin(), spans.end());
        if (interleaved)
          std::inplace_merge(dst.begin(), middle, dst.end(),
                             [](auto a, auto b) { return a.lower < b.lower; });
      }
    }
  }
  ValidateBodyRegions(bodies);
  return joined;
}

int EbXLineCursor::XSign(IntVect const& node) {
  if (!surface_.bounds.contains(node))
    return -1;
  auto const key = Line(node, 0);
  int const x = node[0];
  if (key != line_ || x < last_x_) {
    line_ = key;
    remaining_ = FindLine(surface_, key);
  }
  last_x_ = x;
  // Keep the first span ending at or beyond x, including point contacts.
  if (!remaining_.empty() && remaining_.front().upper < x)
    remaining_ = SpansFrom(remaining_, x);
  if (remaining_.empty() || remaining_.front().lower > x)
    return -1;
  return SpanSign(remaining_.front(), 0, x);
}

bool EbSolidCenters::Contains(IntVect const& cell) {
  auto const node = scale_.Center(cell);
  // Only strict x-interior is solid. A transverse contact never is.
  return cursor_.XSign(node) > 0;
}

std::optional<IntVect> EbSolidCenters::FirstNonSolid(Box const& region) {
  for (BoxIterator it(region); it.ok(); ++it)
    if (!Contains(it()))
      return it();
  return std::nullopt;
}

int EbSurface::Sign(IntVect const& node) const {
  return bounds.contains(node) ? NodeSign(*this, node) : -1;
}

BaseFab<signed char> EbSurface::NodeSigns(Box const& domain) const {
  auto const nodes = ClipNodes(domain).inside;
  if (!nodes.ok())
    return {};
  BaseFab<signed char> result(nodes, 1);
  result.setVal(-1);
  auto const values = result.array();
  // Look up each grid line once. Preserve the same axis priority as Sign.
  for (int axis = 0; axis < 3; ++axis) {
    Box plane = nodes;
    int const lo = nodes.smallEnd(axis), hi = nodes.bigEnd(axis);
    plane.setBig(axis, lo);
    LoopConcurrentOnCpu(plane, [&](IntVect node) noexcept {
      for (auto const& span : Overlaps(*this, Line(node, axis), lo, hi)) {
        auto mark = [&](int coordinate) {
          node[axis] = coordinate;
          auto& value = values(node);
          if (value < 0)
            value = SpanSign(span, axis, coordinate);
        };
        if (axis != 0) {
          // Transverse interiors leave the sign unchanged. Test the original
          // endpoints so clipping cannot create a wall at the tile edge.
          auto contact = [&](double point) {
            if (point >= lo && point <= hi && int(point) == point)
              mark(int(point));
          };
          contact(span.lower);
          if (span.upper != span.lower)
            contact(span.upper);
          continue;
        }
        int const first = int(std::ceil(std::max(double(lo), span.lower)));
        int const last = int(std::floor(std::min(double(hi), span.upper)));
        for (int x = first; x <= last; ++x)
          mark(x);
      }
    });
  }
  return result;
}

double EbSurface::Intercept(IntVect const& node, int axis) const {
  auto const key = Line(node, axis);
  for (auto const& span : Overlaps(*this, key, node[axis], node[axis] + 1)) {
    for (double position : {span.lower, span.upper}) {
      if (position >= node[axis] && position <= node[axis] + 1)
        return position;
    }
  }
  Unresolved(key, node[axis], "missing edge intercept");
}

int EbShop::Sign(IntVect const& node) const {
  if (signs && signs.contains(node))
    return signs(node);
  return surface->Sign(node);
}

int EbShop::getBoxType(Box const& box, Geometry const&, RunOn,
                       Box const&) const {
  auto const phases = InspectNodes(*this, box, NodeQuery::BoxType);
  if (phases.Mixed())
    return mixedcells;
  return phases.fluid ? allregular : allcovered;
}

void EbShop::fillFab(BaseFab<double>& phi, Geometry const&, RunOn,
                     Box const&) const {
  auto const values = phi.array();
  LoopConcurrentOnCpu(phi.box(), [&](IntVect const& node) noexcept {
    values(node) = Sign(node);
  });
}

void EbShop::getIntercept(Array<Array4<double>, 3> const& intercept,
                          Array<Array4<EB2::Type_t const>, 3> const& types,
                          Array4<double const> const& phi, Geometry const&,
                          RunOn, Box const&) const {
  for (int axis = 0; axis < 3; ++axis) {
    auto const& data = intercept[axis];
    auto const& type = types[axis];
    auto const step = IntVect::TheDimensionVector(axis);
    Box const box{data};
    auto const lo = lbound(box), end = amrex::end(box);
    // Preserve the first missing-intercept exception in x-fast order.
    for (int k = lo.z; k < end.z; ++k)
      for (int j = lo.y; j < end.y; ++j)
        for (int i = lo.x; i < end.x; ++i) {
          if (type(i, j, k) != EB2::Type::irregular) {
            data(i, j, k) = EB2::no_intercept;
            continue;
          }
          IntVect const node(i, j, k);
          auto const high = node + step;
          if (phi(node) == 0.)
            data(node) = node[axis];
          else if (phi(high) == 0.)
            data(node) = high[axis];
          else
            data(node) = surface->Intercept(node, axis);
        }
  }
}
} // namespace lbm3d::preprocess
