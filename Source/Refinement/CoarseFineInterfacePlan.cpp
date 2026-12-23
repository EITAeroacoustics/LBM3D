#include "CoarseFineInterface.H"
#include "CoarseFineStateAccess.H"

#include <CheckedRefinement.H>
#include <Distribution.H>
#include <DeviceTable.H>
#include <LBM3D.H>
#include <OddBoundaryLinks.H>

#include <AMReX_BaseFab.H>
#include <AMReX_BoxIterator.H>
#include <AMReX_BoxList.H>
#include <AMReX_DistributionMapping.H>
#include <AMReX_Gpu.H>
#include <AMReX_MFIter.H>
#if LBM_ENABLE_TEST_HOOKS
#include <MpiProfile.H>
#endif

#include <utility>
#include <vector>

using namespace amrex;

namespace lbm3d {

using Access = detail::CoarseFineStateAccess;

namespace {

// Check each box before forming its volume, and the sum before adding it.
Long CoveredCells(BoxArray const& boxes, Box const& bounds) {
  Long const capacity = bounds.numPts();
  Long cells = 0;
  for (int i = 0; i < boxes.size(); ++i) {
    auto const box = boxes[i];
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
        box.ok() && bounds.contains(box) && box.numPts() <= capacity - cells,
        "Coarse-fine coverage exceeds the checked 2:1 bounds or cell count.");
    cells += box.numPts();
  }
  return cells;
}

using Hits = std::vector<std::pair<int, Box>>;

void MarkIntersections(BaseFab<unsigned char>& dst, BoxArray const& boxes,
                       unsigned char value, Hits& hits) {
  hits.clear();
  boxes.intersections(dst.box(), hits);
  for (auto const& hit : hits)
    dst.setVal<RunOn::Host>(value, hit.second);
}

// Use the union of all shell segments and covered parents, including those
// owned by other ranks. One parent ghost covers two fine ghost cells.
void FillShellMask(detail::ShellMask& mask, BoxArray const& shell,
                   BoxArray const& covered) {
  BaseFab<unsigned char> host(The_Cpu_Arena());
  BaseFab<unsigned char> region(The_Cpu_Arena());
  Hits hits;
  for (MFIter mfi(mask, false); mfi.isValid(); ++mfi) {
    auto& fab = mask[mfi];
    auto const& box = fab.box();
    host.resize(box, 1);
    region.resize(amrex::grow(box, 1), 1);
    region.setVal<RunOn::Host>(0);
    constexpr unsigned char interface_cell = 1, covered_cell = 2;
    MarkIntersections(region, shell, interface_cell, hits);
    MarkIntersections(region, covered, covered_cell, hits);
    for (BoxIterator it(box); it.ok(); ++it) {
      auto const tag = region(it());
      if (tag != interface_cell) {
        host(it()) = tag == covered_cell ? detail::shell_covered : 0;
        continue;
      }
      int axes = 0, covered_faces = 0;
      for (int axis = 0; axis < 3; ++axis) {
        auto minus = it(), plus = it();
        --minus[axis];
        ++plus[axis];
        auto const left = region(minus), right = region(plus);
        if (left == interface_cell && right == interface_cell)
          axes |= 1 << axis;
        covered_faces += (left == covered_cell) + (right == covered_cell);
      }
      // Uniform split at reentrant corners and one-cell gaps.
      host(it()) = covered_faces < 2 ? axes : 0;
    }
    // Finish the upload before resizing the host scratch for the next FAB.
    Gpu::copy(Gpu::hostToDevice, host.dataPtr(), host.dataPtr() + box.numPts(),
              fab.dataPtr());
  }
}

} // namespace

void CoarseFineInterface::ValidateGeometry(Geometry const& parent,
                                           Geometry const& fine) {
  auto const expected_fine_domain = detail::CheckedFineDomain(parent.Domain());
  bool same_physical_domain = true;
  for (int axis = 0; axis < 3; ++axis) {
    same_physical_domain = same_physical_domain &&
                           parent.ProbLo(axis) == fine.ProbLo(axis) &&
                           parent.ProbHi(axis) == fine.ProbHi(axis) &&
                           parent.isPeriodic(axis) == fine.isPeriodic(axis);
  }
  AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
      fine.Domain() == expected_fine_domain && same_physical_domain,
      "Fixed 2:1 refinement requires the fine index domain to refine the "
      "parent domain and both levels to share physical bounds and "
      "periodicity.");
}

void CoarseFineInterface::ValidateLayout(BoxArray const& parent_boxes,
                                         BoxArray const& fine_boxes,
                                         BoxArray const& coarse_covered) {
  // This entry point also accepts layouts without a Geometry. Bound the
  // indices before counting cells, refining the coverage or growing its guard.
  AMREX_ALWAYS_ASSERT_WITH_MESSAGE(!coarse_covered.empty(),
                                   "Fine coverage must not be empty.");
  auto const coarse_bounds = coarse_covered.minimalBox();
  auto const fine_bounds = detail::CheckedFineDomain(coarse_bounds);
  Long const fine_cells = CoveredCells(fine_boxes, fine_bounds);
  Long const coarse_cells = CoveredCells(coarse_covered, coarse_bounds);
  AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
      fine_cells % 8 == 0 && coarse_cells == fine_cells / 8,
      "Fine boxes must contain complete eight-cell children at ratio 2:1.");
  BoxArray expected_fine_coverage = coarse_covered;
  expected_fine_coverage.refine(2);
  AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
      expected_fine_coverage.contains(fine_boxes) &&
          fine_boxes.contains(expected_fine_coverage),
      "Fine boxes must cover exactly the 2:1 refinement of the coarse "
      "covered cells.");
  auto required = coarse_covered;
  required.grow(2);
  AMREX_ALWAYS_ASSERT_WITH_MESSAGE(parent_boxes.contains(required, true),
                                   "Fine coverage requires two valid parent "
                                   "cells on every coarse-fine side.");
}

CoarseFineInterface::CoarseFineInterface(LBM3D& coarse, LBM3D& fine,
                                         BoxArray const& coarse_covered)
    : CoarseFineInterface(coarse, fine, coarse_covered, nullptr) {}

CoarseFineInterface::CoarseFineInterface(
    LBM3D& coarse, LBM3D& fine, BoxArray const& coarse_covered,
    detail::PopulationStaging* hierarchy_workspace)
    : m_coarse(coarse), m_fine(fine) {
  auto const& parent_boxes = Access::State(coarse).boxArray();
  auto const& fine_boxes = Access::State(fine).boxArray();
  AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
      Access::IsInitialized(coarse) && Access::IsInitialized(fine) &&
          fine.TimeStep() * 2.0 == coarse.TimeStep() &&
          !Access::HasBodyForce(coarse) && !Access::HasBodyForce(fine),
      "CoarseFineInterface requires initialized, unforced, aligned 2:1 AA "
      "levels with complete eight-cell fine children.");
  if (!hierarchy_workspace) {
    ValidateGeometry(coarse.DomainGeometry(), fine.DomainGeometry());
    ValidateLayout(parent_boxes, fine_boxes, coarse_covered);
  }
#if LBM_ENABLE_TEST_HOOKS
  double const start = amrex::second();
#endif
  if (Access::HasExtrapolation(coarse)) {
    auto const& geom = coarse.DomainGeometry();
    Box sources = geom.Domain();
    for (int d = 0; d < 3; ++d)
      if (geom.isPeriodic(d))
        sources.grow(d, 1);
    auto& state = Access::State(coarse);
    std::vector<detail::BoundarySlot> slots;
    for (MFIter mfi(state, false); mfi.isValid(); ++mfi) {
      auto& fab = state[mfi];
      detail::VisitOddBoundaryLinks(
          mfi.validbox(), geom, [&](Box const& region, int slot) {
            Box const reachable = region & sources;
            for (BoxIterator cell(reachable); cell.ok(); ++cell) {
              slots.push_back(fab.dataPtr(slot) + fab.box().index(cell()));
            }
          });
    }
    if (!slots.empty()) {
      m_boundary_slots.resize(slots.size());
      m_boundary_values.resize(slots.size());
      Gpu::copy(Gpu::hostToDevice, slots.begin(), slots.end(),
                m_boundary_slots.begin());
    }
  }
  // Include internal holes as well as the outer interface. AMReX simplifies
  // the union, so bound the resulting slabs by the parent-scale patch size.
  BoxArray shell_boxes(amrex::GetBndryCells(coarse_covered, 1));
  IntVect limit(1);
  for (int i = 0; i < coarse_covered.size(); ++i)
    limit.max(coarse_covered[i].length());
  shell_boxes.maxSize(limit);
  // Parent snapshots copy all directions. Keep the shell next to those
  // donors and reuse its ownership when refining the same boxes.
  auto const shell_mapping =
      amrex::MakeSimilarDM(shell_boxes, parent_boxes,
                           Access::State(coarse).DistributionMap(), IntVect(1));
  auto const fine_shell = amrex::refine(shell_boxes, 2);
#if LBM_ENABLE_TEST_HOOKS
  double const mapped = amrex::second();
#endif
  m_coarse_shell.define(shell_boxes, shell_mapping, d3q19::ndir, 2);
  m_shell_mask.define(shell_boxes, shell_mapping, 1, 1);
  FillShellMask(m_shell_mask, shell_boxes, coarse_covered);
  m_restrict_shell_values.define(shell_boxes, shell_mapping, d3q19::ndir, 0);
  {
    std::vector<detail::RestrictionGroup> groups;
    for (int local = 0; local < m_restrict_shell_values.local_size(); ++local) {
      auto const& box =
          shell_boxes[m_restrict_shell_values.IndexArray()[local]];
      BoxIndexer const cells(box);
      for (Long first = 0; first < box.numPts();
           first += detail::RestrictionGroup::width)
        groups.push_back({cells, first, local});
    }
    detail::CopyToDevice(groups, m_restriction_groups);
  }
  m_fine_transfer_stage.define(fine_shell, shell_mapping, d3q19::ndir, 0);

  m_exchange = std::make_unique<detail::CoarseFineExchange>(
      Access::State(fine), m_fine_transfer_stage, Access::State(coarse),
      m_coarse_shell);
  if (hierarchy_workspace)
    m_exchange->Share(*hierarchy_workspace);
#if LBM_ENABLE_TEST_HOOKS
  profile::ReportInterface(coarse.DomainGeometry().CellSize(0), shell_boxes,
                           m_coarse_shell.IndexArray().size(), mapped - start,
                           amrex::second() - start);
#endif
}

std::size_t CoarseFineInterface::FieldBytes() const {
  return LocalFabBytes(m_coarse_shell) + LocalFabBytes(m_fine_transfer_stage) +
         LocalFabBytes(m_restrict_shell_values) + LocalFabBytes(m_shell_mask);
}

} // namespace lbm3d
