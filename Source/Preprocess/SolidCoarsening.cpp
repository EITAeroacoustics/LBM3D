#include <GridQuery.H>
#include "SolidCoarsening.H"
#include "EbAudit.H"
#include "EbGeometry.H"
#include <algorithm>
#include <sstream>
#include <stdexcept>
#include <AMReX_BoxIterator.H>
#include <AMReX_MFIter.H>
#include <AMReX_ParallelDescriptor.H>

namespace lbm3d::preprocess {
namespace {
using namespace amrex;

void InspectFinest(EbSurface const& surface, AmrMesh const& mesh,
                   std::vector<int>* keep) {
  int const finest = mesh.finestLevel();
  auto const& boxes = mesh.boxArray(finest);
  auto const& mapping = mesh.DistributionMap(finest);
  auto const& geometry = mesh.Geom(finest);
  std::vector<case_io::EbBlock> plans;
  auto const fluid =
      BuildEbGeometry(surface, 0, boxes, mapping, geometry, nullptr, plans);
  if (!keep) {
    AuditEbTransport(boxes, mapping, geometry, fluid, plans,
                     EbAuditRouting::GeneratedNeighbors);
    return;
  }
  // Regular fluid cells are implicit. Only an explicit zero-volume record
  // for every cell can qualify a whole block for removal.
  for (auto const& block : fluid) {
    if (static_cast<Long>(block.fluid_cells.size()) !=
            boxes[block.box_id].numPts() ||
        !block.facets.empty() ||
        std::any_of(block.fluid_cells.begin(), block.fluid_cells.end(),
                    [](auto const& cell) { return cell.volume != 0.; }))
      (*keep)[block.box_id] = 1;
  }
  grid::Hits hits;
  for (auto const& plan : plans) {
    auto const home = boxes[plan.box_id];
    auto protect = [&](Box const& support) {
      if (home.contains(support)) {
        (*keep)[plan.box_id] = 1;
        return;
      }
      grid::Intersections(boxes, support, hits);
      for (auto const& hit : hits)
        (*keep)[hit.first] = 1;
    };
    for (auto const& boundary : plan.boundaries) {
      IntVect const cell(boundary.cell);
      protect(grow(Box(cell, cell), 2));
    }
    for (auto const& source : plan.sources) {
      IntVect const cell(source.source);
      auto const guard = grow(Box(cell, cell), 2);
      protect(guard);
      for (auto const& dir : source.directions)
        for (auto const& route : dir.routes) {
          IntVect const target(route.target);
          if (!guard.contains(target))
            protect(Box(target, target));
        }
    }
    for (auto const& gradient : plan.gradients) {
      IntVect const source(gradient.source_cell);
      auto const guard = grow(Box(source, source), 2);
      for (auto const& neighbor : gradient.neighbors) {
        IntVect const target(neighbor.cell);
        if (!guard.contains(target))
          protect(Box(target, target));
      }
    }
  }
}
} // namespace

void CheckFinestTransport(EbSurface const& surface,
                          amrex::AmrMesh const& mesh) {
  InspectFinest(surface, mesh, nullptr);
}

void MarkSolidGuards(EbSurface const& surface, amrex::AmrMesh const& mesh,
                     int level, std::vector<int>& guards) {
  int const finest = mesh.finestLevel();
  auto const& boxes = mesh.boxArray(level);
  if (level == finest) {
    // The surface bounds can rule out removals, never authorize them.
    // Avoid a second EB2 build for small solids spanning only mixed blocks.
    bool candidate = false;
    for (int i = 0; i < boxes.size(); ++i) {
      if (!surface.bounds.contains(refine(boxes[i], surface.subdivisions)))
        guards[i] = 1;
      else
        candidate = true;
    }
    if (candidate)
      InspectFinest(surface, mesh, &guards);
  } else {
    guards.assign(boxes.size(), 0);
    auto const child = coarsen(mesh.boxArray(level + 1), 2);
    // Every boundary and its ancestors are already protected. Uncovered
    // parents use exactly the EB2 sign test used by BuildEbGeometry.
    int const ratio = surface.subdivisions * (1 << (finest - level));
    for (MFIter mfi(boxes, mesh.DistributionMap(level), false); mfi.isValid();
         ++mfi) {
      int const i = mfi.index();
      // Query the retained child union on the owner only. The reduction
      // below combines these marks with the local solid classification.
      if (child.intersects(mfi.validbox(), 2)) {
        guards[i] = 1;
        continue;
      }
      for (BoxIterator it(mfi.validbox()); it.ok(); ++it) {
        if (surface.Sign(it() * ratio + IntVect(ratio / 2)) <= 0) {
          guards[i] = 1;
          break;
        }
      }
    }
  }
  // The layout is replicated, but all cell and transport data remain local.
  ParallelDescriptor::ReduceIntMax(guards.data(), boxes.size());
  if (std::find(guards.begin(), guards.end(), 0) == guards.end())
    return;
  auto const& parent_boxes = mesh.boxArray(level - 1);
  auto const& parent_owners = mesh.DistributionMap(level - 1);
  int const parent_ratio = surface.subdivisions * (1 << (finest - level + 1));
  grid::Hits parents;
  for (int i = 0; i < boxes.size(); ++i) {
    if (guards[i])
      continue;
    // The parent rank already owns the EB2 lines for these centers.
    // A fluid parent here contradicts the fine classification.
    grid::ParentOverlaps(parent_boxes, boxes[i], 2, parents);
    for (auto const& hit : parents) {
      if (parent_owners[hit.first] != ParallelDescriptor::MyProc())
        continue;
      for (BoxIterator it(hit.second); it.ok(); ++it) {
        if (surface.Sign(it() * parent_ratio + IntVect(parent_ratio / 2)) <=
            0) {
          std::ostringstream error;
          error << "Cannot coarsen L" << level << " block " << boxes[i]
                << " above non-solid parent " << it();
          throw std::invalid_argument(error.str());
        }
      }
    }
  }
}
} // namespace lbm3d::preprocess
