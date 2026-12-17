#include "FwhGeometry.H"
#include "FwhTopology.H"

#include <AMReX_BoxIterator.H>
#include <AMReX_EB2.H>
#include <AMReX_EB2_IF_Box.H>
#include <AMReX_EB2_IF_Cylinder.H>
#include <AMReX_EB2_IF_Parser.H>
#include <AMReX_EB2_IF_Sphere.H>
#include <AMReX_EBFabFactory.H>
#include <AMReX_ParallelContext.H>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <unordered_map>
#include <variant>

namespace lbm3d::preprocess::fwh {
namespace {
using namespace amrex;
using Shape = input::FwhShape;

[[noreturn]] void Reject(IntVect const& node, std::string const& reason) {
  std::ostringstream message;
  message << reason << " at EB2 cell " << node;
  throw std::invalid_argument(message.str());
}

// Use global integer EB coordinates even inside a local tile. This keeps
// shared edges bitwise identical when an AMReX block changes owner.
struct Lattice {
  Point origin;
  IntVect start, extent;
  int ratio;
  double spacing;

  explicit Lattice(Geometry const& geom, bool half)
      : origin{}, start(geom.Domain().smallEnd()),
        extent(geom.Domain().length()), ratio(half ? 2 : 1),
        spacing(geom.CellSize(0) / ratio) {
    Id capacity = std::numeric_limits<Id>::max() / 4;
    for (int d = 0; d < 3; ++d) {
      origin[d] = geom.ProbLo(d);
      if (!(spacing > 0.) || !std::isfinite(spacing) ||
          std::abs(geom.CellSize(d) / ratio - spacing) > 1.e-12 * spacing ||
          extent[d] > (std::numeric_limits<int>::max() - 64) / ratio)
        throw std::invalid_argument(
            "invalid cubic flow grid or EB2 index overflow");
      extent[d] *= ratio;
      capacity /= extent[d] + 1;
    }
    if (!capacity)
      throw std::invalid_argument("EB2 lattice exceeds stable ID range");
  }
  Id Index(IntVect const& p) const {
    return (Id(p[2]) * (extent[1] + 1) + p[1]) * (extent[0] + 1) + p[0];
  }
  double Physical(int d, double coordinate) const {
    return origin[d] + coordinate * spacing;
  }
  double Grid(int d, double coordinate) const {
    return (coordinate - origin[d]) / spacing;
  }
};

Bounds Prepare(Surface& surface, Lattice const& grid, Geometry const& geom,
               std::array<int, 6> const& coarsen_planes) {
  auto const& spec = surface.request;
  Bounds lattice;
  for (int d = 0; d < 3; d++) {
    bool const axial = spec.shape == Shape::Cylinder && spec.axis == d;
    double const radius = axial ? spec.length * .5 : spec.radius;
    double lo = spec.center[d] - radius, hi = spec.center[d] + radius;
    if (spec.shape == Shape::Box || spec.search_explicit) {
      lo = spec.lower[d];
      hi = spec.upper[d];
    } else if (spec.shape == Shape::Implicit) {
      lo = geom.ProbLo(d);
      hi = geom.ProbHi(d);
    }
    if (!(lo < hi && lo >= geom.ProbLo(d) && hi <= geom.ProbHi(d)))
      throw std::invalid_argument("invalid or out-of-domain bounds on " +
                                  std::string(1, "xyz"[d]));
    surface.requested.lower[d] = lo;
    surface.requested.upper[d] = hi;
    auto align = [&](double value, int side) {
      int const shift = coarsen_planes[2 * d + side];
      if (shift < 0 || shift > surface.level)
        throw std::invalid_argument("invalid common plane level");
      double const step = std::ldexp(double(grid.ratio), shift);
      double const lower = std::floor(grid.Grid(d, value) / step) * step;
      // A single tie rule for both ends, also for negative physical origins.
      return value <= grid.Physical(d, lower + .5 * step) ? lower
                                                          : lower + step;
    };
    bool const snap = spec.shape == Shape::Box || axial;
    double const left = snap ? align(lo, 0) : grid.Grid(d, lo);
    double const right = snap ? align(hi, 1) : grid.Grid(d, hi);
    if (!(left < right))
      throw std::invalid_argument("alignment collapsed bounds on " +
                                  std::string(1, "xyz"[d]));
    if (spec.shape != Shape::Implicit && (left <= 0 || right >= grid.extent[d]))
      throw std::invalid_argument("surface reaches domain boundary");
    lattice.lower[d] = left;
    lattice.upper[d] = right;
    surface.actual.lower[d] = snap ? grid.Physical(d, left) : lo;
    surface.actual.upper[d] = snap ? grid.Physical(d, right) : hi;
    surface.shift.lower[d] = surface.actual.lower[d] - lo;
    surface.shift.upper[d] = surface.actual.upper[d] - hi;
  }
  return lattice;
}

// ParserIF sees physical coordinates. Restrict guard-cell queries to the
// requested search box. A zero or inside value on its skin invalidates it;
// never generate a cap to close a truncated implicit surface.
// EB2 can evaluate the functor from an OpenMP region. Record the first
// invalid point without allocating or throwing inside the noexcept callback.
struct EvaluationError {
  std::atomic_flag seen{};
  Point position{};
  bool nonfinite = false;
  void Check() const {
    if (!seen.test())
      return;
    std::ostringstream message;
    message << (nonfinite ? "non-finite expression"
                          : "implicit surface reaches search boundary")
            << " at (" << position[0] << "," << position[1] << ","
            << position[2] << ")";
    throw std::invalid_argument(message.str());
  }
};

struct Expression {
  EB2::ParserIF function;
  Lattice const* grid;
  Bounds bounds;
  EvaluationError* failure;
  double operator()(Point const& p) const noexcept {
    Point position;
    bool boundary = false;
    for (int d = 0; d < 3; d++) {
      double const value = grid->Physical(d, p[d]);
      position[d] = std::clamp(value, bounds.lower[d], bounds.upper[d]);
      boundary |= value <= bounds.lower[d] || value >= bounds.upper[d];
    }
    double const value = function(position);
    if (!std::isfinite(value) || (boundary && value >= 0.)) {
      if (!failure->seen.test_and_set()) {
        failure->position = position;
        failure->nonfinite = !std::isfinite(value);
      }
      return -1.;
    }
    return value;
  }
};

struct Function {
  std::variant<EB2::BoxIF, EB2::CylinderIF, EB2::SphereIF, Expression> implicit;
  double operator()(Point const& point) const noexcept {
    return std::visit([&](auto const& f) { return f(point); }, implicit);
  }
};

Function MakeFunction(Surface const& surface, Lattice const& grid,
                      Bounds const& bounds, Parser& parser,
                      EvaluationError& failure) {
  auto const& spec = surface.request;
  if (spec.shape == Shape::Box)
    return {EB2::BoxIF(bounds.lower, bounds.upper, false)};
  if (spec.shape == Shape::Implicit) {
    parser.define(spec.expression);
    parser.registerVariables({"x", "y", "z"});
    return {Expression{EB2::ParserIF(parser.compile<3>()), &grid,
                       surface.actual, &failure}};
  }
  Point center;
  for (int d = 0; d < 3; d++)
    center[d] = grid.Grid(d, spec.center[d]);
  if (spec.shape == Shape::Sphere)
    return {EB2::SphereIF(spec.radius / grid.spacing, center, false)};
  int const axis = spec.axis;
  center[axis] = .5 * (bounds.lower[axis] + bounds.upper[axis]);
  return {EB2::CylinderIF(spec.radius / grid.spacing,
                          bounds.upper[axis] - bounds.lower[axis], axis, center,
                          false)};
}

struct Corner {
  Id id;
  Point offset;
};

// Invert the midpoint of each open EB2 edge, as in IBM MakeFacet.
// Exact lattice endpoints share a node ID across all three edge directions.
std::vector<Corner> Ring(EBFArrayBoxFactory const& factory, MFIter const& it,
                         IntVect const& node, Lattice const& grid,
                         Point const& normal) {
  auto const phi = factory.getLevelSet().const_array(it);
  std::vector<Corner> ring;
  ring.reserve(6);
  for (int axis = 0; axis < 3; axis++) {
    auto const& edge = (*factory.getEdgeCent()[axis])[it];
    auto const unit = IntVect::TheDimensionVector(axis);
    for (int corner = 0; corner < 4; corner++) {
      auto lo = node;
      lo[(axis + 1) % 3] += corner & 1;
      lo[(axis + 2) % 3] += corner >> 1;
      double const value = edge(lo, 0);
      if (value == 1. || value == -1.)
        continue;
      auto hi = lo + unit;
      double const t = 2 * value + (phi(lo) < phi(hi) ? 1. : 0.);
      if (!(t >= 0. && t <= 1.))
        Reject(node, "invalid edge intercept");
      Id const id = 4 * grid.Index(t == 1. ? hi : lo) +
                    (t == 0. || t == 1. ? 0 : axis + 1);
      if (std::any_of(ring.begin(), ring.end(),
                      [&](auto const& p) { return p.id == id; }))
        continue;
      Point offset;
      for (int d = 0; d < 3; d++)
        offset[d] = (lo[d] - node[d]) + (d == axis ? t : 0.);
      ring.push_back({id, offset});
    }
  }
  if (ring.size() < 3)
    Reject(node, "degenerate ring");
  int axis = 0;
  for (int d = 1; d < 3; d++)
    if (std::abs(normal[d]) > std::abs(normal[axis]))
      axis = d;
  int const u = (axis + 1) % 3, v = (axis + 2) % 3;
  Point center{};
  for (auto const& p : ring)
    for (int d = 0; d < 3; d++)
      center[d] += p.offset[d] / ring.size();
  auto angle = [&](Corner const& p) {
    return std::atan2(p.offset[v] - center[v], p.offset[u] - center[u]);
  };
  std::sort(ring.begin(), ring.end(),
            [&](auto const& a, auto const& b) { return angle(a) < angle(b); });
  if (normal[axis] < 0.)
    std::reverse(ring.begin(), ring.end());
  // Compare the whole directed ring, including non-coplanar polygons.
  Point vector{};
  for (std::size_t i = 0; i < ring.size(); i++) {
    auto const& a = ring[i].offset;
    auto const& b = ring[(i + 1) % ring.size()].offset;
    for (int d = 0; d < 3; d++) {
      int const j = (d + 1) % 3, k = (d + 2) % 3;
      vector[d] += .5 * (a[j] * b[k] - a[k] * b[j]);
    }
  }
  double const area = factory.getBndryArea()[it](node, 0);
  for (int d = 0; d < 3; d++)
    if (!(std::abs(vector[d] - normal[d] * area) <=
          128 * std::numeric_limits<double>::epsilon() * (1. + area)))
      Reject(node, "ring and EB2 area vector disagree");
  return ring;
}

void Append(Surface const& surface, CutTile& batch, Lattice const& grid,
            EBFArrayBoxFactory const& factory, MFIter const& it,
            IntVect const& node, int block) {
  auto& facet = batch.facets.emplace_back();
  facet.patch = 0;
  facet.id = grid.Index(node);
  facet.block = block;
  facet.cell = coarsen(node, grid.ratio) + grid.start;
  facet.area =
      factory.getBndryArea()[it](node, 0) * grid.spacing * grid.spacing;
  if (!(facet.area > 0.) || !std::isfinite(facet.area))
    Reject(node, "invalid area");
  for (int d = 0; d < 3; d++) {
    double const offset = factory.getBndryCent()[it](node, d);
    if (!(std::abs(offset) <= .5))
      Reject(node, "invalid EB2 centroid");
    facet.centroid[d] = grid.Physical(d, node[d] + .5 + offset);
    facet.normal[d] = -factory.getBndryNormal()[it](node, d);
  }
  auto const& spec = surface.request;
  auto const& normal = facet.normal;
  if (!(std::abs(std::hypot(normal[0], normal[1], normal[2]) - 1.) < 1.e-12))
    Reject(node, "invalid unit normal");
  if (spec.shape == Shape::Box) {
    int axis = 0;
    for (int d = 1; d < 3; d++)
      if (std::abs(normal[d]) > std::abs(normal[axis]))
        axis = d;
    if (std::abs(normal[axis]) < 1. - 1.e-12)
      Reject(node, "mixed box faces");
    facet.patch = 2 * axis + (normal[axis] > 0.);
  } else if (spec.shape == Shape::Cylinder) {
    double const axial = facet.normal[spec.axis];
    if (std::abs(axial) > 1.e-10 && std::abs(axial) < 1. - 1.e-10)
      Reject(node, "mixed cylinder cap and side");
    facet.patch = std::abs(axial) < .5 ? 0 : (axial < 0. ? 1 : 2);
  }
  auto const ring = Ring(factory, it, node, grid, facet.normal);
  facet.first = batch.corners.size();
  facet.count = ring.size();
  for (auto const& corner : ring) {
    Point position;
    for (int d = 0; d < 3; d++) {
      position[d] = grid.Physical(d, node[d] + corner.offset[d]);
      if (spec.shape == Shape::Implicit &&
          !(position[d] > surface.actual.lower[d] &&
            position[d] < surface.actual.upper[d]))
        Reject(node, "surface touches search boundary");
    }
    batch.corners.push_back({corner.id, position});
  }
}

// A point contact can turn into a thin EB2 neck. Probe the two open
// sides around an exact zero on the geometric lattice before accepting
// a single connected ring mesh. This is a resolution check only. No
// probe point participates in the construction or movement of a facet.
void CheckZeroNodes(Function const& function, Box const& tile) {
  Box const shell(IntVect(-1), IntVect(1));
  auto const nodes = surroundingNodes(tile);
  for (BoxIterator it(nodes); it.ok(); ++it) {
    auto const& node = it();
    if (function({double(node[0]), double(node[1]), double(node[2])}) != 0.)
      continue;
    std::array<int, 27> sign{};
    for (BoxIterator sample(shell); sample.ok(); ++sample) {
      auto const& delta = sample();
      if (delta == IntVect(0))
        continue;
      Point point;
      for (int d = 0; d < 3; d++)
        point[d] = node[d] + .25 * delta[d];
      double const value = function(point);
      sign[shell.index(delta)] = (value > 0.) - (value < 0.);
    }
    for (int side : {-1, 1}) {
      std::array<IntVect, 26> queue;
      int count = 0;
      for (BoxIterator seed(shell); seed.ok(); ++seed) {
        if (sign[shell.index(seed())] != side)
          continue;
        if (count)
          Reject(node, "point contact or disconnected implicit neighborhood");
        queue[count++] = seed();
        sign[shell.index(seed())] = 0;
        for (int next = 0; next < count; ++next)
          for (int d = 0; d < 3; d++)
            for (int step : {-1, 1}) {
              auto neighbor = queue[next];
              neighbor[d] += step;
              if (shell.contains(neighbor) &&
                  sign[shell.index(neighbor)] == side) {
                sign[shell.index(neighbor)] = 0;
                queue[count++] = neighbor;
              }
            }
      }
      if (!count)
        Reject(node, "unresolved implicit neighborhood");
    }
  }
}

using Shop = EB2::GeometryShop<Function>;
constexpr int tile_extent = 24;
void BuildTile(Surface const& surface, CutTile& batch, Lattice const& grid,
               Shop const& shop, Box const& tile, int block) {
  // EB2 scales its zero-node tolerance with ProbHi. A variable tile
  // extent changes cap-rim intercepts even at identical global edges.
  // Use a fixed unit-lattice extent and at least four guard cells per side.
  auto const lo = tile.smallEnd() - IntVect(4);
  Box const domain(lo, lo + IntVect(tile_extent + 7));
  RealBox const physical({0., 0., 0.},
                         {double(domain.length(0)), double(domain.length(1)),
                          double(domain.length(2))});
  Geometry const geom(domain, physical, 0, {0, 0, 0});
  if (shop.getBoxType(surroundingNodes(tile), geom, RunOn::Cpu,
                      surroundingNodes(domain)) != Shop::mixedcells)
    return;
  if (surface.request.shape == Shape::Implicit)
    CheckZeroNodes(shop.GetImpFunc(), tile);
  EB2::IndexSpaceImp<Shop> index(shop, geom, 0, 0, 0, true, true, 0);
  BoxArray const local(tile);
  DistributionMapping const owner(local);
  auto factory =
      makeEBFabFactory(&index, geom, local, owner, {0, 0, 0}, EBSupport::full);
  for (MFIter it(factory->getVolFrac()); it.isValid(); ++it) {
    auto flags = factory->getMultiEBCellFlagFab().const_array(it);
    for (BoxIterator cell(tile); cell.ok(); ++cell) {
      auto const& node = cell();
      if (flags(node).isMultiValued())
        Reject(node, "unresolved multiple cuts");
      if (flags(node).isSingleValued())
        Append(surface, batch, grid, *factory, it, node, block);
    }
  }
}
struct LocalContext {
  LocalContext() { ParallelContext::push(MPI_COMM_SELF); }
  ~LocalContext() { ParallelContext::pop(); }
};
} // namespace

Bounds ActualBounds(input::FwhSurface const& request, int level,
                    Geometry const& geometry) {
  Surface s{};
  s.request = request;
  s.level = level;
  Prepare(s, Lattice(geometry, false), geometry, {});
  return s.actual;
}
Surface Cut(input::FwhSurface const& request, int level,
            Geometry const& geometry, BoxArray const& boxes,
            DistributionMapping const& mapping,
            std::array<int, 6> const& coarsen_planes, BoxArray const* exclude,
            bool halo, TileSink const& sink) {
  Surface result{};
  result.level = level;
  result.request = request;
  std::string failure;
  try {
    if (level < 0 || level > 16 || request.axis < 0 || request.axis > 2)
      throw std::invalid_argument("invalid candidate level or cylinder axis");
    Lattice const grid(geometry, request.half_cell);
    Bounds const bounds = Prepare(result, grid, geometry, coarsen_planes);
    Parser parser;
    EvaluationError evaluation;
    Shop const shop(MakeFunction(result, grid, bounds, parser, evaluation));
    Box search;
    for (int d = 0; d < 3; d++) {
      search.setSmall(d, std::max(0, int(std::floor(bounds.lower[d])) - 1));
      search.setBig(
          d, std::min(grid.extent[d] - 1, int(std::ceil(bounds.upper[d]))));
    }
    CutTile batch;
    FabArrayBase const layout(boxes, mapping, 1, 0);
    LocalContext context;
    for (int block : layout.IndexArray()) {
      auto const owned = refine(boxes[block] - grid.start, grid.ratio);
      // Search already includes both possible owners of an aligned plane.
      // A halo alone cannot give a block ownership outside this box.
      if (!owned.intersects(search))
        continue;
      auto const region = grow(owned, halo ? 1 : 0) & search;
      if (!region.ok())
        continue;
      BoxList tiles(region);
      if (exclude) {
        auto const active =
            exclude->complementIn(grow(boxes[block], halo ? 1 : 0));
        tiles.clear();
        for (auto const& box : active.data()) {
          auto cut = refine(box - grid.start, grid.ratio) & region;
          if (cut.ok())
            tiles.push_back(cut);
        }
      }
      tiles.maxSize(tile_extent);
      if (tiles.isEmpty())
        continue;
      BoxArray const tile_boxes(tiles);
      for (int index = 0; index < tile_boxes.size(); ++index) {
        batch.facets.clear();
        batch.corners.clear();
        BuildTile(result, batch, grid, shop, tile_boxes[index], block);
        evaluation.Check();
        sink(batch, tile_boxes, index);
      }
    }
  } catch (std::exception const& error) {
    failure = error.what();
  }
  CheckCollectively(result, failure);
  return result;
}
Surface Build(input::FwhSurface const& request, int level,
              Geometry const& geometry, BoxArray const& boxes,
              DistributionMapping const& mapping,
              std::array<int, 6> const& coarsen_planes) {
  // The standalone geometry contract keeps individual EB2 facets.
  Surface mesh{};
  std::unordered_map<Id, std::size_t> rows;
  auto collect = [&](CutTile const& batch, BoxArray const&, int) {
    for (auto const& raw : batch.facets) {
      auto& face = mesh.facets.emplace_back(Facet{raw});
      face.first = mesh.connectivity.size();
      for (std::size_t j = 0; j < raw.count; ++j) {
        auto const& vertex = batch.corners[raw.first + j];
        auto [it, inserted] = rows.try_emplace(vertex.id, mesh.vertices.size());
        if (inserted)
          mesh.vertices.push_back(vertex);
        else if (mesh.vertices[it->second].position != vertex.position)
          throw std::invalid_argument("inconsistent shared vertex");
        mesh.connectivity.push_back(it->second);
      }
    }
  };
  auto result = Cut(request, level, geometry, boxes, mapping, coarsen_planes,
                    nullptr, false, collect);
  result.vertices = std::move(mesh.vertices);
  result.connectivity = std::move(mesh.connectivity);
  result.facets = std::move(mesh.facets);
  ValidateTopology(result);
  return result;
}
} // namespace lbm3d::preprocess::fwh
