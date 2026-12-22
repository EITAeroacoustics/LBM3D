#include <AMReX_BLProfiler.H>
#include "EbGeometry.H"
#include "EbTransport.H"
#include "PopulationGradientPlan.H"
#include "ParallelGeometry.H"

#include <AMReX_BaseFab.H>
#include <AMReX_BoxIterator.H>
#include <AMReX_Loop.H>
#include <AMReX_LUSolver.H>
#include <AMReX_FabArrayBase.H>
#include <AMReX_MultiCutFab.H>
#include <AMReX_MultiFab.H>
#include <AMReX_ParallelContext.H>
#include <AMReX_PODVector.H>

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
  bool candidate = false;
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

VolumeMoment CellMoment(case_io::TransportMoment const& data,
                        IntVect const& cell, Geometry const& geometry) {
  double const dx = geometry.CellSize(0);
  VolumeMoment m{};
  m.volume = data.volume;
  if (m.volume > 0.)
    for (int d = 0; d < 3; ++d)
      m.centroid[d] = geometry.ProbLo(d) + cell[d] * dx +
                      data.first_moment[d] / data.volume;
  return m;
}

// Only the measures and accepted source indices are needed for gradients.
// Keep the transport view and its per-candidate scratch local to this pass.
std::vector<CellIndex>
BuildTileSources(EBFArrayBoxFactory const& factory, MFIter const& it, int n,
                 Geometry const& geometry, BoxArray const& boxes,
                 SurfelBoxData& fluid, case_io::EbBlock& plan,
                 BaseFab<CellMeasure>& measures) {
  Box const tile = coarsen(it.validbox(), n);
  double const dx = geometry.CellSize(0);
  double const volume = dx * dx * dx;
  auto const flags = factory.getMultiEBCellFlagFab().const_array(it);
  auto const alpha = factory.getVolFrac().const_array(it);
  double const h = dx / n;
  EbTransportView view(factory, it, n, h);
  auto const& region = measures.box();
  auto const cells = measures.array();
  LoopOnCpu(region, [&](IntVect const& cell) noexcept {
    auto& data = cells(cell);
    Box const children = refine(Box(cell, cell), n);
    // Preserve the x-fastest order of the volume and moment sums.
    LoopOnCpu(children, [&](IntVect const& node) noexcept {
      auto const flag = flags(node);
      data.regular &= flag.isRegular();
      if (flag.isCovered())
        return;
      double const fraction = alpha(node);
      data.fluid.volume += fraction;
      for (int d = 0; d < 3; ++d) {
        double const shift =
            flag.isRegular() ? 0. : factory.getCentroid()[it](node, d);
        data.fluid.first_moment[d] +=
            fraction * (node[d] - children.smallEnd(d) + 0.5 + shift);
      }
    });
    data.fluid.volume *= volume / (n * n * n);
    for (double& m : data.fluid.first_moment)
      m *= volume / (n * n * n) * h;
  });
  auto const measure = measures.const_array();
  // Every guard queried below is a subset of this expanded tile. Only a
  // mixed tile near a block edge needs a search across the finest layout.
  auto const support = grow(tile, 2);
  BoxList gaps;
  if (!boxes[fluid.box_id].contains(support))
    boxes.complementIn(gaps, support);
  // A radius-two guard touches a gap iff its center is in the grown gap.
  for (auto& gap : gaps.data())
    gap.grow(2);
  auto supported = [&](IntVect const& cell) {
    return std::none_of(gaps.data().begin(), gaps.data().end(),
                        [&](Box const& gap) { return gap.contains(cell); });
  };
  // Only the center's candidate flag changes. Compact in tile order below.
  LoopConcurrentOnCpu(tile, [&](int i, int j, int k) noexcept {
    auto& center = cells(i, j, k);
    if (!center.regular) {
      center.candidate = center.fluid.volume != 0.;
      return;
    }
    for (int z = k - 1; z <= k + 1; ++z)
      for (int y = j - 1; y <= j + 1; ++y)
        for (int x = i - 1; x <= i + 1; ++x)
          if (!measure(x, y, z).regular) {
            center.candidate = true;
            return;
          }
  });
  PODVector<IntVect> candidates;
  for (BoxIterator cell_it(tile); cell_it.ok(); ++cell_it) {
    auto const cell = cell_it();
    if (!measure(cell).regular) {
      auto const m = CellMoment(measure(cell).fluid, cell, geometry);
      fluid.fluid_cells.push_back({Index(cell), m.volume, m.centroid});
      if (m.volume == 0.)
        continue;
      if (!supported(cell))
        Reject(cell, "boundary outside finest support");
      CheckConnectivity(refine(Box(cell, cell), n), flags);
      plan.boundaries.push_back(
          Boundary(factory, it, cell, n, h, geometry, fluid));
    }
    if (measure(cell).candidate)
      candidates.push_back(cell);
  }
  std::vector<EbTransportCell> results(candidates.size());
  auto trace = [&](std::size_t position) {
    auto const& cell = candidates[position];
    auto data = view.Build(cell);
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
  };
  ParallelGeometry(candidates.size(), GeometryWorkerCount(), trace);
  std::vector<CellIndex> sources;
  sources.reserve(candidates.size());
  for (auto& source : results) {
    if (source.fluid.volume == 0.)
      continue;
    IntVect const cell(source.source);
    // Nonregular candidates with fluid passed the boundary check above.
    if (measure(cell).regular && !supported(cell))
      Reject(cell, "source outside finest support");
    sources.push_back(source.source);
    plan.sources.push_back(std::move(source));
  }
  return sources;
}

// AMReX rebuilds each bounded tile from the same global lattice coordinates.
// The extra guard isolates the transport halo from artificial domain edges.
void BuildTile(Box const& tile, EbSurface const& surface,
               Geometry const& geometry, BoxArray const& boxes,
               SurfelBoxData& fluid, case_io::EbBlock& plan) {
  int const n = surface.subdivisions;
  Box const fine = refine(tile, n);
  constexpr int reach = 1;
  Box const domain = refine(grow(tile, reach + 2), n);
  RealBox const physical({0., 0., 0.},
                         {double(domain.length(0)), double(domain.length(1)),
                          double(domain.length(2))});
  Geometry const geom(domain, physical, 0, {0, 0, 0});
  EbShop shop{&surface};
  int const type =
      shop.getBoxType(surroundingNodes(domain), geom, RunOn::Cpu, domain);
  if (type == EbShop::allregular)
    return;
  if (type == EbShop::allcovered) {
    for (BoxIterator it(tile); it.ok(); ++it)
      fluid.fluid_cells.push_back({Index(it()), 0., {}});
    return;
  }
  auto const signs = surface.NodeSigns(surroundingNodes(domain));
  shop.signs = signs.const_array();
  EB2::IndexSpaceImp<EbShop> index(shop, geom, 0, 0, 0, true, true, 0);
  BoxArray const grids(fine);
  DistributionMapping const owner(grids);
  auto const fine_data =
      makeEBFabFactory(&index, geom, grids, owner,
                       {reach * n, reach * n, reach * n}, EBSupport::full);
  for (MFIter it(fine_data->getVolFrac()); it.isValid(); ++it) {
    Box const region = grow(tile, 1);
    BaseFab<CellMeasure> measures(region, 1);
    auto sources = BuildTileSources(*fine_data, it, n, geometry, boxes, fluid,
                                    plan, measures);
    auto const measure = measures.const_array();
    auto moment = [&](CellIndex const& key) {
      IntVect const cell(key);
      return CellMoment(measure(cell).fluid, cell, geometry);
    };
    // Each accepted source has complete two-cell support. Its one-cell
    // gradient stencil only needs to stay inside the local measure array.
    auto gradients = BuildPopulationGradientPlan(
        std::move(sources), moment,
        [&](CellIndex const& cell) { return region.contains(IntVect(cell)); });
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
                std::vector<case_io::EbBlock>& plans) {
  BL_PROFILE("LBM.BuildEbGeometry");
  int const ratio =
      CheckedEbScale(geometry.Domain(), levels_to_finest, surface.subdivisions);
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
      if (!region.ok())
        continue;
      auto const visible = covered->complementIn(region);
      for (auto const& part : visible.data()) {
        for (BoxIterator it(part); it.ok(); ++it) {
          auto const node = it() * ratio + IntVect(ratio / 2);
          if (surface.Sign(node) > 0)
            block.fluid_cells.push_back({Index(it()), 0., {}});
        }
      }
      // A fragmented complement need not follow the original x-fastest order.
      if (visible.size() > 1)
        std::sort(block.fluid_cells.begin(), block.fluid_cells.end(),
                  [&](auto const& a, auto const& b) {
                    return region.index(IntVect(a.cell)) <
                           region.index(IntVect(b.cell));
                  });
    } else {
      auto& plan = plans.emplace_back();
      plan.box_id = id;
      if (!region.ok())
        continue;
      LocalContext context;
      BoxList tiles(region);
      tiles.maxSize(64 / ratio);
      for (auto const& tile : tiles.data())
        BuildTile(tile, surface, geometry, boxes, block, plan);
    }
  }
  return output;
}

} // namespace lbm3d::preprocess
