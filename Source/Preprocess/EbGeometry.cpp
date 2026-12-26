#include <AMReX_BLProfiler.H>
#include <AMReX_BLassert.H>
#include "EbGeometry.H"
#include "CapacityLimits.H"
#include "EbGuards.H"
#include "EbSubdivisions.H"
#include "EbTransport.H"
#include <OwnedBoxes.H>
#include "PopulationGradientPlan.H"
#include "ParallelGeometry.H"

#include <AMReX_BaseFab.H>
#include <AMReX_BoxIterator.H>
#include <AMReX_EB2_MultiGFab.H>
#include <AMReX_EBData.H>
#include <AMReX_FabArrayBase.H>
#include <AMReX_Loop.H>
#include <AMReX_LUSolver.H>
#include <AMReX_MultiFab.H>
#include <AMReX_ParallelContext.H>
#include <AMReX_PODVector.H>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <span>
#include <sstream>
#include <stdexcept>
#include <utility>

namespace lbm3d::preprocess {
namespace {
using namespace amrex;

struct LocalContext {
  LocalContext() { ParallelContext::push(MPI_COMM_SELF); }
  ~LocalContext() { ParallelContext::pop(); }
};

[[noreturn]] void Reject(IntVect const& cell, char const* reason) {
  std::ostringstream out;
  out << "EB2 at finest cell " << cell << ": " << reason
      << "; refine the grid or enlarge the finest patch.";
  throw std::invalid_argument(out.str());
}

void CheckConnectivity(Box const& fine, Array4<EBCellFlag const> const& flags,
                       int fluid_subcells) {
  AMREX_ASSERT(fine.numPts() <= eb_max_subcells);
  std::array<bool, eb_max_subcells> seen{};
  std::array<IntVect, eb_max_subcells> queue;
  int count = 0;
  for (BoxIterator it(fine); it.ok(); ++it) {
    if (!flags(it()).isCovered()) {
      queue[count++] = it();
      seen[fine.index(it())] = true;
      break;
    }
  }

  for (int i = 0; i < count; ++i) {
    for (auto const face : eb_faces) {
      auto const unit = IntVect::TheDimensionVector(face.coordDir());
      auto const next = face.isLow() ? queue[i] - unit : queue[i] + unit;
      if (fine.contains(next) && !seen[fine.index(next)] &&
          !flags(next).isCovered() && EbLinkConnected(flags, queue[i], next)) {
        seen[fine.index(next)] = true;
        queue[count++] = next;
      }
    }
  }
  if (count != fluid_subcells)
    Reject(amrex::coarsen(fine.smallEnd(), fine.length(0)),
           "disconnected fluid regions");
}

// Reduce the EB2 measures themselves. A second level-set reconstruction
// would lose subcell faces when a chord misses all coarser nodes.
struct CellMeasure {
  case_io::TransportMoment fluid;
  bool regular = true;
  bool candidate = false;
  static_assert(eb_max_subcells <= std::numeric_limits<std::uint16_t>::max());
  std::uint16_t fluid_subcells = 0;
  int gradient_slot = -1;
};

// Borrow only for this MFIter entry. A full EB factory can still have
// unallocated cut data on an individual grid.
struct EbTileGeometry {
  using Tag = EBData_t;
  using Field = Array4<double const>;
  Box domain;
  EbCellFields const& cells;
  Field area, boundary_center, normal, phi;
  std::array<Field, 3> edge, aperture, face_center;

  EbTileGeometry(EbTransportView const& view, Geometry const& geometry)
      : domain(refine(geometry.Domain(), view.Subdivisions())),
        cells(view.Cells()) {
    // EbTransportView has already required a centroid for every cut cell
    // in the tile and its halo.
    if (!cells.centroid)
      return;
    auto const& data = view.Data();
    area = data.get<Tag::bndryarea>();
    boundary_center = data.get<Tag::bndrycent>();
    normal = data.get<Tag::bndrynorm>();
    phi = data.get<Tag::levelset>();
    edge = {data.get<Tag::ecx>(), data.get<Tag::ecy>(), data.get<Tag::ecz>()};
    aperture = {data.get<Tag::apx>(), data.get<Tag::apy>(),
                data.get<Tag::apz>()};
    face_center = {data.get<Tag::fcx>(), data.get<Tag::fcy>(),
                   data.get<Tag::fcz>()};
  }
};

// EB2 stores the midpoint of the open part of each cut edge relative to
// its centre. Invert that midpoint, using the EB2 level set for the open
// endpoint. Shared edges use the same global lattice address on every rank.
SurfelFacetData MakeFacet(EbTileGeometry const& eb, IntVect const& node,
                          CellIndex const& parent, Geometry const& geometry,
                          int n) {
  auto const& domain = eb.domain;
  auto const& phi = eb.phi;
  SurfelFacetData facet{};
  facet.subcell_id = domain.index(node);
  facet.surfel_cell = parent;
  auto& points = facet.vertices;
  for (int axis = 0; axis < 3; ++axis) {
    facet.normal[axis] = -eb.normal(node, axis);
    auto const& edge = eb.edge[axis];
    if (!edge)
      Reject(node, "missing EB2 edge centroid");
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

case_io::EbBoundary Boundary(EbTileGeometry const& eb, IntVect const& cell,
                             Box const& children, double h,
                             Geometry const& geometry, SurfelBoxData& block) {
  case_io::EbBoundary data;
  data.cell = cell.toArray();
  auto const& origin = children.smallEnd();
  int const n = children.length(0);
  for (BoxIterator sub(children); sub.ok(); ++sub) {
    auto const& node = sub();
    if (!eb.cells.flags(node).isSingleValued())
      continue;
    if (!eb.area || !eb.boundary_center || !eb.normal)
      Reject(cell, "missing EB2 boundary data");
    double const area = eb.area(node, 0) * h * h;
    if (area > 0.)
      block.facets.push_back(MakeFacet(eb, node, data.cell, geometry, n));
    data.area += area;
    for (int d = 0; d < 3; ++d) {
      data.centroid[d] +=
          area * (node[d] - origin[d] + 0.5 + eb.boundary_center(node, d)) * h;
      data.normal[d] += area * eb.normal(node, d);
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
  for (std::size_t face = 0; face < eb_faces.size(); ++face) {
    auto const orientation = eb_faces[face];
    int const axis = orientation.coordDir();
    if (!eb.aperture[axis])
      Reject(cell, "missing EB2 face area fraction");
    auto const plane = bdryNode(children, orientation);
    double weight = 0.;
    for (BoxIterator sub(plane); sub.ok(); ++sub) {
      double const fraction = eb.aperture[axis](sub(), 0);
      if (fraction == 0.)
        continue;
      weight += fraction;
      if (fraction != 1. && !eb.face_center[axis])
        Reject(cell, "missing EB2 face centroid");
      for (int d = 0; d < 2; ++d) {
        int const tangent = d + (d >= axis);
        double const shift =
            fraction == 1. ? 0. : eb.face_center[axis](sub(), d);
        data.face_centroid[face][d] +=
            fraction * (sub()[tangent] - origin[tangent] + 0.5 + shift) * h;
      }
    }
    data.aperture[face] = weight / (n * n);
    if (weight > 0.)
      for (double& value : data.face_centroid[face])
        value /= weight;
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
PODVector<CellIndex>
BuildTileSources(EBFArrayBoxFactory const& factory, MFIter const& it, int n,
                 Geometry const& geometry, BoxArray const& boxes,
                 SurfelBoxData& fluid, case_io::EbBlock& plan,
                 BaseFab<CellMeasure>& measures) {
  double const dx = geometry.CellSize(0);
  double const volume = dx * dx * dx;
  double const h = dx / n;
  EbTransportView const view(factory, it, n, h);
  auto const& tile = view.ValidBox();
  EbTileGeometry const eb(view, geometry);
  auto const& region = measures.box();
  auto const cells = measures.array();
  LoopConcurrentOnCpu(region, [&](IntVect const& cell) noexcept {
    auto& data = cells(cell);
    Box const children = refine(Box(cell, cell), n);
    // Preserve the x-fastest order of the volume and moment sums.
    LoopOnCpu(children, [&](IntVect const& node) noexcept {
      auto const flag = eb.cells.flags(node);
      data.regular &= flag.isRegular();
      if (flag.isCovered())
        return;
      // Connectivity counts noncovered flags, regardless of volume fraction.
      ++data.fluid_subcells;
      double const fraction = eb.cells.fraction(node);
      data.fluid.volume += fraction;
      for (int d = 0; d < 3; ++d) {
        double const shift = flag.isRegular() ? 0. : eb.cells.centroid(node, d);
        data.fluid.first_moment[d] +=
            fraction * (node[d] - children.smallEnd(d) + 0.5 + shift);
      }
    });
    data.fluid.volume *= volume / (n * n * n);
    for (double& m : data.fluid.first_moment)
      m *= volume / (n * n * n) * h;
  });
  auto const measure = measures.const_array();
  EbTileGuards const guards(boxes, fluid.box_id, tile);
  // Only the center's candidate flag changes. Compact in tile order below.
  LoopConcurrentOnCpu(tile, [&](IntVect const& cell) noexcept {
    auto& center = cells(cell);
    if (!center.regular) {
      center.candidate = center.fluid.volume != 0.;
      return;
    }
    auto const neighborhood = EbTransportRegion(Box(cell, cell));
    bool near_cut = false;
    LoopOnCpu(neighborhood, [&](IntVect const& node) noexcept {
      near_cut |= !measure(node).regular;
    });
    center.candidate = near_cut;
  });
  PODVector<CellIndex> candidates;
  for (BoxIterator cell_it(tile); cell_it.ok(); ++cell_it) {
    auto const cell = cell_it();
    if (!measure(cell).regular) {
      auto const m = CellMoment(measure(cell).fluid, cell, geometry);
      fluid.fluid_cells.push_back({cell.toArray(), m.volume, m.centroid});
      if (m.volume == 0.)
        continue;
      if (!guards.Covers(cell))
        Reject(cell, "boundary outside finest support");
      Box const children = refine(Box(cell, cell), n);
      CheckConnectivity(children, eb.cells.flags, measure(cell).fluid_subcells);
      plan.boundaries.push_back(
          Boundary(eb, cell, children, h, geometry, fluid));
    }
    if (measure(cell).candidate)
      candidates.push_back(cell.toArray());
  }
  std::vector<EbTransportCell> results(candidates.size());
  auto trace = [&](std::size_t position) {
    IntVect const cell(candidates[position]);
    // Every candidate has a nonregular source or neighbor in this halo.
    auto data = view.Build(cell, EbTransportView::Halo::Nonregular);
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
  // All traces have joined. Reuse the index buffer in tile order, writing
  // at most one accepted source for each candidate.
  std::size_t source_count = 0;
  auto const accepted = [](EbTransportCell const& source) {
    return source.fluid.volume != 0.;
  };
  for (auto pos = results.begin(); pos != results.end(); ++pos) {
    auto& source = *pos;
    if (!accepted(source))
      continue;
    IntVect const cell(source.source);
    // Nonregular candidates with fluid passed the boundary check above.
    if (measure(cell).regular && !guards.Covers(cell))
      Reject(cell, "source outside finest support");
    candidates[source_count++] = source.source;
    auto const size = plan.sources.size();
    if (size == plan.sources.capacity()) {
      // Count only the accepted suffix, at most once per tile. Leave room
      // for geometric growth when many small tiles feed the same block.
      auto const pending =
          static_cast<std::size_t>(std::count_if(pos, results.end(), accepted));
      auto const growth = std::min(size / 8, plan.sources.max_size() - size);
      plan.sources.reserve(size + std::max(pending, growth));
    }
    plan.sources.push_back(std::move(source));
  }
  candidates.resize(source_count);
  return candidates;
}

// Borrow this tile's completed measures for one gradient plan. The transport
// halo covers the one-cell stencil. Only the cache slots may still change.
class EbGradientView {
  Array4<CellMeasure> measures;
  Geometry const& geometry;

public:
  EbGradientView(BaseFab<CellMeasure>& data, Geometry const& grid)
      : measures(data.array()), geometry(grid) {}

  bool Contains(CellIndex const& key) const {
    return measures.contains(IntVect(key));
  }

  VolumeMoment Moment(CellIndex const& key) const {
    IntVect const cell(key);
    return CellMoment(measures(cell).fluid, cell, geometry);
  }

  int& Slot(CellIndex const& key) const {
    return measures(IntVect(key)).gradient_slot;
  }

  auto Build(PODVector<CellIndex>& sources) const {
    return preprocess::detail::BuildIndexedGradientPlan<
        PODVector<VolumeMoment>>(
        sources.data(), sources.size(),
        [this](CellIndex const& cell) { return Moment(cell); },
        [this](CellIndex const& cell) { return Contains(cell); },
        [this](CellIndex const& cell) -> int& { return Slot(cell); });
  }
};

// Tile-local EB2 extents. Only the transport region is in parent cells.
// The reconstruction buffer isolates transport from artificial domain edges.
// It is independent of the finest-level coverage guard and the sign cache.
struct EbTileLayout {
  static constexpr int reconstruction_buffer = 2;
  Box fine, region, domain, nodes;
  int halo;

  EbTileLayout(Box const& tile, int n)
      : fine(refine(tile, n)), region(EbTransportRegion(tile)),
        domain(refine(grow(region, reconstruction_buffer), n)),
        nodes(surroundingNodes(domain)), halo(EbTransportHalo(n)) {}

  Box SignNodes() const { return grow(nodes, EB2::GFab::ng); }

  // Basic and volume data serve the entire transport halo. Boundary,
  // face and edge fields only serve valid children. AMReX includes their
  // staggered high endpoints in the valid boxes, even with zero ghosts.
  Vector<int> FactoryGhosts() const { return {halo, halo, 0}; }
};

void BuildTile(Box const& tile, EbSurface const& surface,
               Geometry const& geometry, BoxArray const& boxes,
               SurfelBoxData& fluid, case_io::EbBlock& plan) {
  int const n = surface.subdivisions;
  EbTileLayout const layout(tile, n);
  auto const& nodes = layout.nodes;
  auto const& domain = layout.domain;
  if (!surface.ClipNodes(nodes).inside.ok())
    return;
  RealBox const physical({0., 0., 0.},
                         {double(domain.length(0)), double(domain.length(1)),
                          double(domain.length(2))});
  Geometry const geom(domain, physical, 0, {0, 0, 0});
  // Share signs with EB2's level-set ghosts. Only the cache grows, so
  // nodes outside the original domain cannot change its classification.
  auto const signs = surface.NodeSigns(layout.SignNodes());
  EbShop shop{&surface, signs.const_array()};
  int const type = shop.getBoxType(nodes, geom, RunOn::Cpu, domain);
  if (type == EbShop::allregular)
    return;
  if (type == EbShop::allcovered) {
    for (BoxIterator it(tile); it.ok(); ++it)
      fluid.fluid_cells.push_back({it().toArray(), 0., {}});
    return;
  }
  EB2::IndexSpaceImp<EbShop> index(shop, geom, 0, 0, 0, true, true, 0);
  BoxArray const grids(layout.fine);
  DistributionMapping const owner(grids);
  auto const fine_data = makeEBFabFactory(
      &index, geom, grids, owner, layout.FactoryGhosts(), EBSupport::full);
  for (MFIter it(fine_data->getVolFrac()); it.isValid(); ++it) {
    BaseFab<CellMeasure> measures(layout.region, 1);
    auto sources = BuildTileSources(*fine_data, it, n, geometry, boxes, fluid,
                                    plan, measures);
    EbGradientView const view(measures, geometry);
    auto gradients = view.Build(sources);
    for (auto& gradient : gradients)
      plan.gradients.push_back(std::move(gradient));
  }
}

struct EbBlockBuilder {
  EbSurface const& surface;
  BoxArray const& boxes;
  Geometry const& geometry;
  EbLevelScale scale;
  Box active;

  EbBlockBuilder(EbSurface const& eb, BoxArray const& layout,
                 Geometry const& geom, int levels_to_finest)
      : surface(eb), boxes(layout), geometry(geom),
        scale(geom.Domain(), levels_to_finest, eb.subdivisions),
        active(EbTransportRegion(
            amrex::coarsen(eb.bounds, scale.SubcellsPerCell()))) {}

  void BuildFinest(int id, SurfelBoxData& block, case_io::EbBlock& plan) const {
    // Empty boxes still participate in ownership, guard checks and writing.
    block.box_id = id;
    plan.box_id = id;
    auto const region = boxes[id] & active;
    if (!region.ok())
      return;
    LocalContext context;
    BoxList tiles(region);
    tiles.maxSize(64 / scale.SubcellsPerCell());
    for (auto const& tile : tiles.data())
      BuildTile(tile, surface, geometry, boxes, block, plan);
  }
};

} // namespace

void VisitFinestEbBlocks(
    EbSurface const& surface, AmrMesh const& mesh,
    std::function<void(SurfelBoxData const&, case_io::EbBlock const&)> const&
        visit) {
  BL_PROFILE("LBM.VisitFinestEbBlocks");
  int const level = mesh.finestLevel();
  auto const& boxes = mesh.boxArray(level);
  auto const& mapping = mesh.DistributionMap(level);
  EbBlockBuilder const builder(surface, boxes, mesh.Geom(level), 0);
  // Match LayoutData's local order without retaining the per-box payloads.
  FabArrayBase const local(boxes, mapping, 1, 0);
  grid::ForEachOwnedBox(local, [&](int id) {
    SurfelBoxData block;
    case_io::EbBlock plan;
    builder.BuildFinest(id, block, plan);
    visit(block, plan);
  });
}

EbLevelData BuildEbGeometry(EbSurface const& surface, int levels_to_finest,
                            BoxArray const& boxes,
                            DistributionMapping const& mapping,
                            Geometry const& geometry, BoxArray const* covered) {
  BL_PROFILE("LBM.BuildEbGeometry");
  EbBlockBuilder const builder(surface, boxes, geometry, levels_to_finest);
  // BuildTile uses its own MFIter inside MPI_COMM_SELF. Traverse local
  // slots directly so the outer layout needs no nested iterator.
  EbLevelData output(boxes, mapping);
  auto const& ids = output.fluid.IndexArray();
  auto const fluid = grid::LocalSlots(output.fluid);
  std::span<case_io::EbBlock> transport;
  if (!covered) {
    output.plans.define(output.fluid.boxArray(),
                        output.fluid.DistributionMap());
    AMREX_ASSERT(output.plans.IndexArray() == ids);
    transport = grid::LocalSlots(output.plans);
  }
  EbSolidCenters centers(surface, builder.scale);
  for (std::size_t slot = 0; slot < fluid.size(); ++slot) {
    int const id = ids[slot];
    auto& block = fluid[slot];
    if (!covered) {
      builder.BuildFinest(id, block, transport[slot]);
      continue;
    }
    block.box_id = id;
    auto const region = boxes[id] & builder.active;
    if (!region.ok())
      continue;
    // All boundary cells must be on the finest level. Uncovered parent
    // cells can only be fully solid or fully fluid.
    auto const visible = covered->complementIn(region);
    for (auto const& part : visible.data()) {
      for (BoxIterator it(part); it.ok(); ++it) {
        if (centers.Contains(it()))
          block.fluid_cells.push_back({it().toArray(), 0., {}});
      }
    }
    // A fragmented complement need not follow the original x-fastest order.
    if (visible.size() > 1)
      std::sort(block.fluid_cells.begin(), block.fluid_cells.end(),
                [&](auto const& a, auto const& b) {
                  return region.index(IntVect(a.cell)) <
                         region.index(IntVect(b.cell));
                });
  }
  return output;
}

} // namespace lbm3d::preprocess
