#include "CoarseFineInterface.H"
#include "CoarseFineStateAccess.H"

#include <CheckedRefinement.H>
#include <Distribution.H>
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

void MarkIntersections(BaseFab<int>& dst, BoxArray const& boxes, int value,
                       Hits& hits) {
  hits.clear();
  boxes.intersections(dst.box(), hits);
  for (auto const& hit : hits)
    dst.setVal<RunOn::Host>(value, hit.second);
}

// Keep scratch local to this build. The synchronous copy finishes before
// resize reuses the CPU allocation for the next (possibly smaller) segment.
template <class Fill> void FillMask(iMultiFab& mask, Fill fill) {
  BaseFab<int> host(The_Cpu_Arena());
  Hits hits;
  for (MFIter mfi(mask, false); mfi.isValid(); ++mfi) {
    auto& fab = mask[mfi];
    host.resize(fab.box(), 1);
    host.setVal<RunOn::Host>(0);
    fill(host, hits);
    Gpu::copy(Gpu::hostToDevice, host.dataPtr(),
              host.dataPtr() + fab.box().numPts(), fab.dataPtr());
  }
}

void FillCoverageMask(iMultiFab& mask, BoxArray const& included) {
  FillMask(mask, [&](BaseFab<int>& host, Hits& hits) {
    MarkIntersections(host, included, 1, hits);
  });
}

// Use the union of all shell segments, including those owned by other ranks.
// A bit identifies an axis with two centered interface neighbors.
void FillGradientMask(iMultiFab& mask, BoxArray const& shell,
                      BoxArray const& covered) {
  BaseFab<int> region(The_Cpu_Arena());
  FillMask(mask, [&](BaseFab<int>& host, Hits& hits) {
    auto const& box = host.box();
    region.resize(amrex::grow(box, 1), 1);
    region.setVal<RunOn::Host>(0);
    constexpr int interface_cell = 1, covered_cell = 2;
    MarkIntersections(region, shell, interface_cell, hits);
    MarkIntersections(region, covered, covered_cell, hits);
    for (BoxIterator it(box); it.ok(); ++it) {
      if (region(it()) != interface_cell)
        continue;
      int axes = 0, covered_faces = 0;
      for (int axis = 0; axis < 3; ++axis) {
        auto minus = it(), plus = it();
        --minus[axis];
        ++plus[axis];
        if (region(minus) == interface_cell && region(plus) == interface_cell)
          axes |= 1 << axis;
        covered_faces +=
            (region(minus) == covered_cell) + (region(plus) == covered_cell);
      }
      // Uniform split at reentrant corners and one-cell gaps.
      if (covered_faces < 2)
        host(it()) = axes;
    }
  });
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
    : m_coarse(coarse), m_fine(fine) {
  auto const& parent_boxes = Access::State(coarse).boxArray();
  auto const& fine_boxes = Access::State(fine).boxArray();
  AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
      Access::IsInitialized(coarse) && Access::IsInitialized(fine) &&
          fine.TimeStep() * 2.0 == coarse.TimeStep() &&
          !Access::HasBodyForce(coarse) && !Access::HasBodyForce(fine),
      "CoarseFineInterface requires initialized, unforced, aligned 2:1 AA "
      "levels with complete eight-cell fine children.");
  ValidateGeometry(coarse.DomainGeometry(), fine.DomainGeometry());
  ValidateLayout(parent_boxes, fine_boxes, coarse_covered);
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
      int const local = state.localindex(mfi.index());
      detail::VisitOddBoundaryLinks(
          mfi.validbox(), geom, [&](Box const& region, int slot) {
            Box const reachable = region & sources;
            for (BoxIterator cell(reachable); cell.ok(); ++cell) {
              auto const& x = cell();
              slots.push_back({local, x[0], x[1], x[2], slot});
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
  m_coarse_gradient_mask.define(shell_boxes, shell_mapping, 1, 1);
  FillGradientMask(m_coarse_gradient_mask, shell_boxes, coarse_covered);
  m_restrict_shell_values.define(shell_boxes, shell_mapping, d3q19::ndir, 0);
  {
    Vector<detail::RestrictionCell> cells;
    for (int local_box = 0; local_box < m_restrict_shell_values.local_size();
         ++local_box) {
      auto const& box =
          shell_boxes[m_restrict_shell_values.IndexArray()[local_box]];
      for (BoxIterator cell(box); cell.ok(); ++cell) {
        auto const& index = cell();
        cells.push_back({local_box, index[0], index[1], index[2]});
      }
    }
    m_restriction_cells.resize(cells.size());
    if (!cells.empty())
      Gpu::copy(Gpu::hostToDevice, cells.begin(), cells.end(),
                m_restriction_cells.begin());
  }
  m_fine_first_step_snapshot.define(fine_shell, shell_mapping, d3q19::ndir, 0);
  m_fine_transfer_stage.define(fine_shell, shell_mapping, d3q19::ndir, 0);
  m_fine_valid_mask.define(fine_shell, shell_mapping, 1, 2);
  FillCoverageMask(m_fine_valid_mask, fine_boxes);

  m_exchange = std::make_unique<detail::CoarseFineExchange>(
      Access::State(fine), m_fine_transfer_stage, Access::State(coarse),
      m_coarse_shell);
#if LBM_ENABLE_TEST_HOOKS
  profile::ReportInterface(coarse.DomainGeometry().CellSize(0), shell_boxes,
                           m_coarse_shell.IndexArray().size(), mapped - start,
                           amrex::second() - start);
#endif
}

std::size_t CoarseFineInterface::FieldBytes() const {
  return LocalFabBytes(m_coarse_shell) +
         LocalFabBytes(m_fine_first_step_snapshot) +
         LocalFabBytes(m_fine_transfer_stage) +
         LocalFabBytes(m_restrict_shell_values) +
         LocalFabBytes(m_coarse_gradient_mask) +
         LocalFabBytes(m_fine_valid_mask);
}

} // namespace lbm3d
