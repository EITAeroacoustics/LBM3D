#include <GridQuery.H>
#include "SolidCoarsening.H"
#include "EbAudit.H"
#include "EbGeometry.H"
#include "EbGuards.H"
#include <OwnedBoxes.H>
#include <algorithm>
#include <sstream>
#include <stdexcept>
#include <AMReX_FabArrayBase.H>
#include <AMReX_LayoutData.H>
#include <AMReX_MFIter.H>
#include <AMReX_ParallelDescriptor.H>
#include <AMReX_ParallelReduce.H>

namespace lbm3d::preprocess {
namespace {
using namespace amrex;

void ProtectFinest(EbSurface const& surface, AmrMesh const& mesh,
                   EbGuardFlags& keep) {
  auto const& boxes = mesh.boxArray(mesh.finestLevel());
  EbGuards protection(boxes, &keep);
  // Marks are monotone. A later solid block cannot erase an earlier
  // neighbor's guard, even if that block has no transport sources.
  auto inspect = [&](SurfelBoxData const& block, case_io::EbBlock const& plan) {
    auto const home = boxes[block.box_id];
    // Regular fluid cells are implicit. Only an explicit zero-volume record
    // for every cell can qualify a whole block for removal.
    if (static_cast<Long>(block.fluid_cells.size()) != home.numPts() ||
        !block.facets.empty() ||
        std::any_of(block.fluid_cells.begin(), block.fluid_cells.end(),
                    [](auto const& cell) { return cell.volume != 0.; }))
      keep[block.box_id] = 1;
    auto protect = [&](Box const& support) {
      if (home.contains(support)) {
        keep[plan.box_id] = 1;
        return;
      }
      protection.Protect(support);
    };
    for (auto const& boundary : plan.boundaries) {
      IntVect const cell(boundary.cell);
      protect(EbGuardRegion(cell));
    }
    for (auto const& source : plan.sources) {
      IntVect const cell(source.source);
      auto const guard = EbGuardRegion(cell);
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
      auto const guard = EbGuardRegion(source);
      for (auto const& neighbor : gradient.neighbors) {
        IntVect const target(neighbor.cell);
        if (!guard.contains(target))
          protect(Box(target, target));
      }
    }
  };
  VisitFinestEbBlocks(surface, mesh, inspect);
}
} // namespace

void CheckFinestTransport(EbSurface const& surface,
                          amrex::AmrMesh const& mesh) {
  int const finest = mesh.finestLevel();
  auto const& boxes = mesh.boxArray(finest);
  auto const& mapping = mesh.DistributionMap(finest);
  auto const& geometry = mesh.Geom(finest);
  LayoutData<case_io::EbBlock> plan_layout;
  auto const fluid_layout = BuildEbGeometry(surface, 0, boxes, mapping,
                                            geometry, nullptr, plan_layout);
  auto const fluid = LocalEbBlocks(fluid_layout);
  auto const plans = LocalEbBlocks(plan_layout);
  AuditEbTransport(boxes, mapping, geometry, fluid, plans,
                   EbAuditRouting::GeneratedNeighbors);
}

amrex::Long MarkSolidGuards(EbSurface const& surface,
                            amrex::AmrMesh const& mesh, int level,
                            EbGuardFlags& guards) {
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
    // Global bounds and the replicated layout give every rank the same
    // decision. With no candidate every guard is already set on every rank.
    if (!candidate)
      return 0;
    ProtectFinest(surface, mesh, guards);
  } else {
    guards.assign(boxes.size(), 0);
    auto const child = coarsen(mesh.boxArray(level + 1), 2);
    // Every boundary and its ancestors are already protected. Uncovered
    // parents use exactly the EB2 sign test used by BuildEbGeometry.
    EbSolidCenters centers(surface,
                           surface.subdivisions * (1 << (finest - level)));
    for (MFIter mfi(boxes, mesh.DistributionMap(level), false); mfi.isValid();
         ++mfi) {
      int const i = mfi.index();
      // Query the retained child union on the owner only. The reduction
      // below combines these marks with the local solid classification.
      if (child.intersects(mfi.validbox(), 2) ||
          centers.FirstNonSolid(mfi.validbox()))
        guards[i] = 1;
    }
  }
  // The layout is replicated, but all cell and transport data remain local.
  if (!guards.empty())
    ParallelAllReduce::Max(guards.data(), boxes.size(),
                           ParallelDescriptor::Communicator());
  auto const removed = std::count(guards.begin(), guards.end(), 0);
  if (!removed)
    return 0;
  auto const& parent_boxes = mesh.boxArray(level - 1);
  auto const& parent_owners = mesh.DistributionMap(level - 1);
  int const parent_ratio = surface.subdivisions * (1 << (finest - level + 1));
  // Only the parent owner has the EB2 lines for these centers.
  EbSolidCenters parents(surface, parent_ratio);
  grid::Hits hits;
  Long first = 0;
  FabArrayBase const local(parent_boxes, parent_owners, 1, 0);
  if (removed > local.IndexArray().size()) {
    // Probe the smaller set. Clipping to a refined parent before coarsening
    // gives the same parent cells as clipping the coarsened child.
    first = boxes.size();
    grid::ForEachOwnedBox(local, [&](int parent) {
      grid::Intersections(boxes, refine(parent_boxes[parent], 2), hits);
      for (auto const& [id, part] : hits)
        if (id < first && !guards[id] &&
            parents.FirstNonSolid(coarsen(part, 2)))
          first = id;
    });
    // On failure replay the first bad child in the original parent order.
  }
  for (Long i = first; i < boxes.size(); ++i) {
    if (guards[i])
      continue;
    grid::ParentOverlaps(parent_boxes, boxes[i], 2, hits);
    for (auto const& [id, part] : hits) {
      if (parent_owners[id] != ParallelDescriptor::MyProc())
        continue;
      if (auto cell = parents.FirstNonSolid(part)) {
        std::ostringstream error;
        error << "Cannot coarsen L" << level << " block " << boxes[i]
              << " above non-solid parent " << *cell;
        throw std::invalid_argument(error.str());
      }
    }
  }
  return removed;
}
} // namespace lbm3d::preprocess
