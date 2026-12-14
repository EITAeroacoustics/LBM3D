#include <AMReX_BLProfiler.H>
#include "EbGeometry.H"
#include "EbTransport.H"
#include "EbWallGroups.H"
#include "EbWallResponse.H"
#include "EbWallSampling.H"
#include "PopulationGradientPlan.H"
#include "ParallelGeometry.H"

#include <AMReX_BoxIterator.H>
#include <AMReX_LUSolver.H>
#include <AMReX_FabArrayBase.H>
#include <AMReX_MultiCutFab.H>
#include <AMReX_MultiFab.H>
#include <AMReX_ParallelContext.H>

#include <algorithm>
#include <cmath>
#include <limits>
#include <sstream>
#include <stdexcept>

namespace lbm3d::preprocess {
namespace {
using namespace amrex;

struct LocalContext {
  LocalContext() { ParallelContext::push(MPI_COMM_SELF); }
  ~LocalContext() { ParallelContext::pop(); }
};

CellIndex Index(IntVect const& cell) { return {cell[0], cell[1], cell[2]}; }

[[noreturn]] void Reject(IntVect const& cell, char const* reason) {
  std::ostringstream out;
  out << "EB2 at finest cell " << cell << ": " << reason
      << "; refine the grid or enlarge the finest patch.";
  throw std::invalid_argument(out.str());
}

void CheckConnectivity(Box const& fine, Array4<EBCellFlag const> const& flags) {
  std::array<bool, 512> seen{};
  std::array<IntVect, 512> queue;
  int count = 0, fluid = 0;
  for (BoxIterator it(fine); it.ok(); ++it) {
    if (!flags(it()).isCovered()) {
      ++fluid;
      if (count == 0) {
        queue[count++] = it();
        seen[fine.index(it())] = true;
      }
    }
  }

  for (int i = 0; i < count; ++i) {
    for (int q = 1; q <= 6; ++q) {
      IntVect const step(d3q19::cx[q], d3q19::cy[q], d3q19::cz[q]);
      auto const next = queue[i] + step;
      if (fine.contains(next) && !seen[fine.index(next)] &&
          !flags(next).isCovered() && flags(queue[i]).isConnected(step) &&
          flags(next).isConnected(step * (-1))) {
        seen[fine.index(next)] = true;
        queue[count++] = next;
      }
    }
  }
  if (count != fluid)
    Reject(amrex::coarsen(fine.smallEnd(), fine.length(0)),
           "disconnected fluid regions");
}

// Reduce the EB2 measures themselves. A second level-set reconstruction
// would lose subcell faces when a chord misses all coarser nodes.
struct CellMeasure {
  case_io::TransportMoment fluid;
  bool regular = true;
};

// EB2 stores the midpoint of the open part of each cut edge relative to
// its centre. Invert that midpoint, using the EB2 level set for the open
// endpoint. Shared edges use the same global lattice address on every rank.
SurfelFacetData MakeFacet(EBFArrayBoxFactory const& factory, MFIter const& it,
                          IntVect const& node, Geometry const& geometry,
                          int n) {
  auto const phi = factory.getLevelSet().const_array(it);
  auto const domain = refine(geometry.Domain(), n);
  SurfelFacetData facet{};
  facet.subcell_id = domain.index(node);
  facet.surfel_cell = Index(coarsen(node, n));
  auto& points = facet.vertices;
  for (int axis = 0; axis < 3; ++axis) {
    facet.normal[axis] = -factory.getBndryNormal()[it](node, axis);
    auto const& edge = (*factory.getEdgeCent()[axis])[it];
    for (int corner = 0; corner < 4; ++corner) {
      auto lo = node;
      lo[(axis + 1) % 3] += corner & 1;
      lo[(axis + 2) % 3] += corner >> 1;
      double const c = edge(lo, 0);
      if (c == 1. || c == -1.)
        continue;
      auto const hi = lo + IntVect::TheDimensionVector(axis);
      double const t = 2 * c + (phi(lo) < phi(hi) ? 1. : 0.);
      if (!(t >= 0. && t <= 1.))
        Reject(node, "invalid EB2 cut edge");
      Point3 vertex{};
      for (int d = 0; d < 3; ++d)
        vertex[d] = geometry.ProbLo(d) +
                    (lo[d] - domain.smallEnd(d) + (d == axis ? t : 0.)) *
                        (geometry.CellSize(d) / n);
      if (std::find(points.begin(), points.end(), vertex) == points.end())
        points.push_back(vertex);
    }
  }
  if (points.size() < 3)
    Reject(node, "degenerate EB2 visualization polygon");
  // Project along the dominant normal axis and wind out of the solid.
  int axis = 0;
  for (int d = 1; d < 3; ++d)
    if (std::abs(facet.normal[d]) > std::abs(facet.normal[axis]))
      axis = d;
  int const u = (axis + 1) % 3;
  int const v = (axis + 2) % 3;
  Point3 center{};
  for (auto const& point : points)
    for (int d = 0; d < 3; ++d)
      center[d] += point[d] / points.size();
  auto angle = [&](Point3 const& p) {
    return std::atan2(p[v] - center[v], p[u] - center[u]);
  };
  std::sort(points.begin(), points.end(),
            [&](auto const& a, auto const& b) { return angle(a) < angle(b); });
  if (facet.normal[axis] < 0.)
    std::reverse(points.begin(), points.end());
  return facet;
}

case_io::EbBoundary Boundary(EBFArrayBoxFactory const& factory,
                             MFIter const& it, IntVect const& cell, int n,
                             double h, Geometry const& geometry,
                             SurfelBoxData& block) {
  case_io::EbBoundary data;
  data.cell = Index(cell);
  auto const origin = cell * n;
  Box const children = refine(Box(cell, cell), n);
  auto const flags = factory.getMultiEBCellFlagFab().const_array(it);
  for (BoxIterator sub(children); sub.ok(); ++sub) {
    auto const& node = sub();
    if (!flags(node).isSingleValued())
      continue;
    double const area = factory.getBndryArea()[it](node, 0) * h * h;
    if (area > 0.)
      block.facets.push_back(MakeFacet(factory, it, node, geometry, n));
    data.area += area;
    for (int d = 0; d < 3; ++d) {
      data.centroid[d] +=
          area *
          (node[d] - origin[d] + 0.5 + factory.getBndryCent()[it](node, d)) * h;
      data.normal[d] += area * factory.getBndryNormal()[it](node, d);
    }
  }
  double const norm =
      std::hypot(data.normal[0], data.normal[1], data.normal[2]);
  if (!(data.area > 0.) ||
      !(norm > 64 * std::numeric_limits<double>::epsilon() * data.area))
    Reject(cell, "unresolved EB2 normal");
  for (int d = 0; d < 3; ++d) {
    data.centroid[d] /= data.area;
    data.normal[d] /= norm;
  }
  for (int axis = 0; axis < 3; ++axis) {
    for (int side = 0; side < 2; ++side) {
      int const face = 2 * axis + side;
      auto plane = children;
      plane.setRange(axis, origin[axis] + side * n);
      double weight = 0.;
      for (BoxIterator sub(plane); sub.ok(); ++sub) {
        double const fraction = (*factory.getAreaFrac()[axis])[it](sub(), 0);
        if (fraction == 0.)
          continue;
        weight += fraction;
        for (int d = 0; d < 2; ++d) {
          int const tangent = d + (d >= axis);
          double const shift =
              fraction == 1. ? 0.
                             : (*factory.getFaceCent()[axis])[it](sub(), d);
          data.face_centroid[face][d] +=
              fraction * (sub()[tangent] - origin[tangent] + 0.5 + shift) * h;
        }
      }
      data.aperture[face] = weight / (n * n);
      if (weight > 0.)
        for (double& value : data.face_centroid[face])
          value /= weight;
    }
  }
  return data;
}

template <class Measure>
void BuildSpinLinks(EbTransportCell const& data, case_io::WallSpin& model,
                    double dx, Measure const& measure) {
  IntVect const cell(data.source);
  // Volume-weighted minimum-norm force couple. Use coordinates
  // relative to the center cell to avoid loss of translation
  // precision.
  Point3 mean{};
  double total = 0;
  auto radius = [&](CellIndex const& key) {
    auto const& support = measure(IntVect(key)).fluid;
    Point3 arm{};
    for (int d = 0; d < 3; ++d)
      arm[d] = (key[d] - cell[d]) * dx +
               support.first_moment[d] / support.volume - mean[d];
    return arm;
  };
  struct Edge {
    CellIndex cell;
    double volume;
  };
  std::vector<Edge> edges;
  for (auto const& dir : data.directions)
    for (auto const& route : dir.routes)
      if (!route.reflections) {
        total += route.departure.volume;
        edges.push_back({route.target, route.departure.volume});
      }
  for (auto const& edge : edges) {
    auto const& support = measure(IntVect(edge.cell)).fluid;
    for (int d = 0; d < 3; ++d)
      mean[d] += edge.volume *
                 ((edge.cell[d] - cell[d]) * dx +
                  support.first_moment[d] / support.volume) /
                 total;
  }
  amrex::Array2D<double, 0, 2, 0, 2, amrex::Order::C> inertia{};
  for (auto const& edge : edges) {
    auto const arm = radius(edge.cell);
    double const rr = arm[0] * arm[0] + arm[1] * arm[1] + arm[2] * arm[2];
    for (int i = 0; i < 3; ++i)
      for (int j = 0; j < 3; ++j)
        inertia(i, j) += edge.volume * ((i == j ? rr : 0.) - arm[i] * arm[j]);
    model.links.push_back({edge.cell, measure(IntVect(edge.cell)).fluid.volume,
                           edge.volume * std::sqrt(rr)});
  }
  double const det =
      inertia(0, 0) *
          (inertia(1, 1) * inertia(2, 2) - inertia(1, 2) * inertia(2, 1)) -
      inertia(0, 1) *
          (inertia(1, 0) * inertia(2, 2) - inertia(1, 2) * inertia(2, 0)) +
      inertia(0, 2) *
          (inertia(1, 0) * inertia(2, 1) - inertia(1, 1) * inertia(2, 0));
  if (!(det > 0))
    Reject(cell, "singular wall spin stencil");
  auto const inverse = amrex::LUSolver<3, double>(inertia).invert();
  double norm = 0;
  for (int i = 0; i < 3; ++i)
    for (int j = 0; j < 3; ++j)
      norm += inverse(i, j) * inverse(i, j);
  if (!std::isfinite(norm))
    Reject(cell, "invalid spin stencil");
  // Decompose the residual angular impulse into forces with zero net
  // impulse. The signed transfer and its norm bound share the same inertia.
  for (std::size_t e = 0; e < edges.size(); ++e) {
    auto& link = model.links[e];
    link.norm *= std::sqrt(norm);
    auto const arm = radius(edges[e].cell);
    for (int axis = 0; axis < 3; ++axis)
      for (int d = 0; d < 3; ++d) {
        int const j = (d + 1) % 3, k = (d + 2) % 3;
        link.transfer[axis][d] = edges[e].volume * (inverse(j, axis) * arm[k] -
                                                    inverse(k, axis) * arm[j]);
      }
  }
}

// AMReX rebuilds each bounded tile from the same global lattice coordinates.
// The extra guard isolates the transport halo from artificial domain edges.
void BuildTile(Box const& tile, EbSurface const& surface,
               Geometry const& geometry, BoxArray const& boxes,
               SurfelBoxData& fluid, case_io::EbBlock& plan) {
  int const n = surface.subdivisions;
  double const dx = geometry.CellSize(0);
  double const volume = dx * dx * dx;
  Box const fine = refine(tile, n);
  int const reach = plan.wall_sampling ? WallSampling::reach : 1;
  Box const domain = refine(grow(tile, reach + 2), n);
  RealBox const physical({0., 0., 0.},
                         {double(domain.length(0)), double(domain.length(1)),
                          double(domain.length(2))});
  Geometry const geom(domain, physical, 0, {0, 0, 0});
  EbShop const shop{&surface};
  int const type =
      shop.getBoxType(surroundingNodes(domain), geom, RunOn::Cpu, domain);
  if (type == EbShop::allregular)
    return;
  if (type == EbShop::allcovered) {
    for (BoxIterator it(tile); it.ok(); ++it)
      fluid.fluid_cells.push_back({Index(it()), 0., {}});
    return;
  }
  EB2::IndexSpaceImp<EbShop> index(shop, geom, 0, 0, 0, true, true, 0);
  BoxArray const grids(fine);
  DistributionMapping const owner(grids);
  auto const fine_data =
      makeEBFabFactory(&index, geom, grids, owner,
                       {reach * n, reach * n, reach * n}, EBSupport::full);
  for (MFIter it(fine_data->getVolFrac()); it.isValid(); ++it) {
    auto const flags = fine_data->getMultiEBCellFlagFab().const_array(it);
    auto const alpha = fine_data->getVolFrac().const_array(it);
    double const h = dx / n;
    if (plan.wall_sampling && fine_data->getMultiEBCellFlagFab()[it].getType(
                                  fine) == FabType::singlevalued) {
      auto patches = boxes;
      patches.refine(n);
      WallSampling builder(*fine_data, it, n, refine(geometry.Domain(), n),
                           patches);
      for (BoxIterator sub(fine); sub.ok(); ++sub) {
        auto const node = sub();
        if (!flags(node).isSingleValued())
          continue;
        case_io::WallStencil stencil{};
        stencil.facet = Index(node);
        stencil.area = fine_data->getBndryArea()[it](node, 0) / (n * n);
        case_io::Point3 center{}, inward{};
        for (int d = 0; d < 3; ++d) {
          center[d] =
              (node[d] + 0.5 + fine_data->getBndryCent()[it](node, d)) / n;
          stencil.normal[d] = fine_data->getBndryNormal()[it](node, d);
          inward[d] = -stencil.normal[d];
        }
        auto const row = builder.Build(node, center, inward, true);
        if (!row.count)
          Reject(amrex::coarsen(node, n),
                 "EB2 facet has no visible fluid support");
        // Check the actual barycenter in transport coordinates, including
        // fluid-centroid nodes, before discarding the EB2 temporary data.
        case_io::Point3 delta{};
        for (int i = 0; i < row.count; ++i) {
          case_io::Point3 point{};
          if (!builder.SourcePosition(row.support[i].cell, point))
            Reject(node, "invalid wall sample source");
          for (int d = 0; d < 3; ++d)
            delta[d] += row.support[i].weight * (point[d] - center[d]);
        }
        double distance = 0, shift = 0;
        for (int d = 0; d < 3; ++d)
          distance += delta[d] * inward[d];
        for (int d = 0; d < 3; ++d) {
          double t = delta[d] - distance * inward[d];
          shift += t * t;
        }
        double const tol = 256 * std::numeric_limits<double>::epsilon() *
                           (1 + std::max({std::abs(node[0]), std::abs(node[1]),
                                          std::abs(node[2])}));
        if (std::abs(distance - row.distance) > tol ||
            std::abs(std::sqrt(shift) - row.tangent_shift) > tol)
          Reject(node, "wall sample moment mismatch");
        stencil.distance = row.distance;
        stencil.tangent_shift = row.tangent_shift;
        for (int i = 0; i < row.count; ++i)
          stencil.support.push_back(
              {Index(row.support[i].cell), row.support[i].weight});
        plan.stencils.push_back(std::move(stencil));
      }
    }
    EbTransportView view(*fine_data, it, n, h);
    Box const region = grow(tile, 1);
    std::vector<CellMeasure> measures(region.numPts());
    for (BoxIterator cell_it(region); cell_it.ok(); ++cell_it) {
      auto const& cell = cell_it();
      auto& data = measures[region.index(cell)];
      Box const children = refine(Box(cell, cell), n);
      for (BoxIterator sub(children); sub.ok(); ++sub) {
        auto const& node = sub();
        auto const flag = flags(node);
        data.regular &= flag.isRegular();
        if (flag.isCovered())
          continue;
        double const fraction = alpha(node);
        data.fluid.volume += fraction;
        for (int d = 0; d < 3; ++d) {
          double const shift =
              flag.isRegular() ? 0. : fine_data->getCentroid()[it](node, d);
          data.fluid.first_moment[d] +=
              fraction * (node[d] - children.smallEnd(d) + 0.5 + shift);
        }
      }
      data.fluid.volume *= volume / (n * n * n);
      for (double& m : data.fluid.first_moment)
        m *= volume / (n * n * n) * h;
    }
    auto measure = [&](IntVect const& cell) -> CellMeasure const& {
      return measures[region.index(cell)];
    };
    auto moment = [&](CellIndex const& key) {
      IntVect const cell(key);
      auto const& data = measure(cell).fluid;
      VolumeMoment m{};
      m.volume = data.volume;
      if (m.volume > 0.)
        for (int d = 0; d < 3; ++d)
          m.centroid[d] = geometry.ProbLo(d) + cell[d] * dx +
                          data.first_moment[d] / data.volume;
      return m;
    };
    std::vector<IntVect> candidates;
    for (BoxIterator cell_it(tile); cell_it.ok(); ++cell_it) {
      auto const cell = cell_it();
      if (!measure(cell).regular) {
        auto const m = moment(Index(cell));
        fluid.fluid_cells.push_back({Index(cell), m.volume, m.centroid});
        if (m.volume == 0.)
          continue;
        if (!boxes.contains(grow(Box(cell, cell), 2), true))
          Reject(cell, "boundary outside finest support");
        CheckConnectivity(refine(Box(cell, cell), n), flags);
        plan.boundaries.push_back(
            Boundary(*fine_data, it, cell, n, h, geometry, fluid));
      }
      for (BoxIterator near(grow(Box(cell, cell), 1)); near.ok(); ++near) {
        if (!measure(near()).regular) {
          candidates.push_back(cell);
          break;
        }
      }
    }
    std::vector<EbTransportCell> results(candidates.size());
    std::vector<case_io::WallSpin> spin(plan.wall_guard ? candidates.size()
                                                        : 0);
    ParallelGeometry(
        candidates.size(), GeometryWorkerCount(), [&](std::size_t position) {
          auto const& cell = candidates[position];
          auto data =
              view.Build(cell, plan.wall_guard ? &spin[position] : nullptr,
                         plan.wall_sampling);
          if (!data.guards.empty())
            BuildSpinLinks(data, spin[position], dx, measure);
          auto const& expected = measure(cell).fluid;
          CheckEbRow(data.fluid, expected, {dx, dx, dx}, n * n * n);
          bool affected = false;
          for (auto& direction : data.directions) {
            if (direction.routes.size() == 1 &&
                direction.routes.front().reflections == 0)
              direction = {};
            else if (!direction.routes.empty())
              affected = true;
          }
          if (affected)
            results[position] = std::move(data);
        });
    for (auto& row : spin)
      if (!row.deposits.empty())
        plan.spin.push_back(std::move(row));
    std::vector<CellIndex> sources;
    for (auto& source : results) {
      if (source.fluid.volume == 0.)
        continue;
      IntVect const cell(source.source);
      if (!boxes.contains(grow(Box(cell, cell), 2), true))
        Reject(cell, "source outside finest support");
      sources.push_back(source.source);
      plan.sources.push_back(std::move(source));
    }
    auto gradients = BuildPopulationGradientPlan(
        std::move(sources), moment,
        [&](CellIndex const& cell) { return boxes.contains(IntVect(cell)); });
    for (auto const& gradient : gradients) {
      case_io::GradientStencilData entry{
          gradient.source_cell, gradient.source_coefficient, {}};
      for (auto const& neighbor : gradient.neighbors)
        entry.neighbors.push_back({neighbor.cell, neighbor.coefficient});
      plan.gradients.push_back(std::move(entry));
    }
  }
}

} // namespace

std::vector<SurfelBoxData>
BuildEbGeometry(EbSurface const& surface, int levels_to_finest,
                BoxArray const& boxes, DistributionMapping const& mapping,
                Geometry const& geometry, BoxArray const* covered,
                std::vector<case_io::EbBlock>& plans, bool wall_guard) {
  BL_PROFILE("LBM.BuildEbGeometry");
  int const ratio = surface.subdivisions * (1 << levels_to_finest);
  auto const active = grow(amrex::coarsen(surface.bounds, ratio), 1);
  std::vector<SurfelBoxData> output;
  // BuildTile uses its own MFIter inside MPI_COMM_SELF. Obtain the local
  // indices without opening a nested iterator or allocating a field.
  FabArrayBase const layout(boxes, mapping, 1, 0);
  for (int id : layout.IndexArray()) {
    auto& block = output.emplace_back();
    block.box_id = id;
    auto const region = boxes[id] & active;
    if (covered) {
      // All boundary cells must be on the finest level. Uncovered parent
      // cells can only be fully solid or fully fluid.
      for (BoxIterator it(region); it.ok(); ++it) {
        if (covered->contains(it()))
          continue;
        auto const node = it() * ratio + IntVect(ratio / 2);
        if (surface.Sign(node) > 0)
          block.fluid_cells.push_back({Index(it()), 0., {}});
      }
    } else {
      auto& plan = plans.emplace_back();
      plan.box_id = id;
      plan.wall_guard = wall_guard;
      plan.wall_sampling = wall_guard && surface.wall_sampling;
      if (!region.ok())
        continue;
      LocalContext context;
      BoxList tiles(region);
      tiles.maxSize(64 / ratio);
      for (auto const& tile : tiles.data())
        BuildTile(tile, surface, geometry, boxes, block, plan);
    }
  }
  if (wall_guard && !covered) {
    auto const roots =
        LabelWallGroups(plans, boxes, mapping, surface.subdivisions);
    if (surface.wall_sampling)
      wall_response::Build(plans, boxes, mapping, surface.subdivisions, roots);
  }
  return output;
}

} // namespace lbm3d::preprocess
