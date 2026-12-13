#include "CoarseFineBoundary.H"
#include "CoarseFineStateAccess.H"

#include <Distribution.H>
#include <LBM3D.H>

#include <AMReX_BaseFab.H>
#include <AMReX_BoxList.H>
#include <AMReX_DistributionMapping.H>
#include <AMReX_Gpu.H>
#include <AMReX_MFIter.H>
#if LBM_ENABLE_TEST_HOOKS
#include <MpiProfile.H>
#endif

using namespace amrex;

namespace lbm3d {

using Access = detail::CoarseFineStateAccess;

namespace {

// Build a device mask once from the case's BoxArrays. Each mask FAB is local
// to an interface segment, so separated refined regions do not allocate a
// dense mask over their bounding box.
void FillCoverageMask(iMultiFab& mask, BoxArray const& included,
                      BoxArray const* excluded = nullptr) {
  for (MFIter mfi(mask, false); mfi.isValid(); ++mfi) {
    auto& fab = mask[mfi];
    Box const box = fab.box();
    BaseFab<int> host(box, 1, The_Cpu_Arena());
    host.setVal<RunOn::Host>(0);
    auto paint = [&](BoxArray const& regions, int value) {
      for (auto const& hit : regions.intersections(box))
        host.setVal<RunOn::Host>(value, hit.second);
    };
    paint(included, 1);
    if (excluded != nullptr) {
      paint(*excluded, 0);
    }
    Gpu::copy(Gpu::hostToDevice, host.dataPtr(), host.dataPtr() + box.numPts(),
              fab.dataPtr());
  }
}

} // namespace

void CoarseFineBoundary::ValidateGeometry(Geometry const& parent,
                                          Geometry const& fine) {
  Box expected_fine_domain = parent.Domain();
  expected_fine_domain.refine(2);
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

void CoarseFineBoundary::ValidateLayout(BoxArray const& parent_boxes,
                                        BoxArray const& fine_boxes,
                                        BoxArray const& coarse_covered) {
  Long const fine_cells = fine_boxes.numPts();
  AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
      fine_cells % 8 == 0 && coarse_covered.numPts() == fine_cells / 8,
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

CoarseFineBoundary::CoarseFineBoundary(LBM3D& coarse, LBM3D& fine,
                                       BoxArray const& coarse_covered)
    : m_coarse(coarse), m_fine(fine) {
  auto const& parent_boxes = Access::State(coarse).boxArray();
  auto const& fine_boxes = Access::State(fine).boxArray();
  AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
      Access::IsInitialized(coarse) && Access::IsInitialized(fine) &&
          fine.TimeStep() * 2.0 == coarse.TimeStep() &&
          !Access::HasBodyForce(coarse) && !Access::HasBodyForce(fine),
      "CoarseFineBoundary requires initialized, unforced, aligned 2:1 AA "
      "levels with complete eight-cell fine children.");
  ValidateGeometry(coarse.DomainGeometry(), fine.DomainGeometry());
  ValidateLayout(parent_boxes, fine_boxes, coarse_covered);
#if LBM_ENABLE_TEST_HOOKS
  double const start = amrex::second();
#endif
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
  m_coarse_valid_mask.define(shell_boxes, shell_mapping, 1, 2);
  FillCoverageMask(m_coarse_valid_mask, parent_boxes);
  m_coarse_donor_mask.define(shell_boxes, shell_mapping, 1, 2);
  FillCoverageMask(m_coarse_donor_mask, parent_boxes, &coarse_covered);
  // The gradient stencil may extend one cell beyond any shell segment. Use
  // the union here so changing how the same interface is tiled cannot alter
  // which donor neighbors contribute to a reconstructed population.
  auto gradient_regions = shell_boxes;
  gradient_regions.grow(1);
  m_coarse_gradient_mask.define(shell_boxes, shell_mapping, 1, 2);
  FillCoverageMask(m_coarse_gradient_mask, gradient_regions);
  m_restrict_shell_values.define(shell_boxes, shell_mapping, d3q19::ndir, 0);
  m_fine_first_step_snapshot.define(fine_shell, shell_mapping, d3q19::ndir, 0);
  m_fine_transfer_stage.define(fine_shell, shell_mapping, d3q19::ndir, 0);
  m_fine_valid_mask.define(fine_shell, shell_mapping, 1, 2);
  FillCoverageMask(m_fine_valid_mask, fine_boxes);

  m_exchange = std::make_unique<detail::FineInterfaceExchange>(
      Access::State(fine), m_fine_transfer_stage, Access::State(coarse),
      m_coarse_shell);
#if LBM_ENABLE_TEST_HOOKS
  profile::ReportInterface(coarse.DomainGeometry().CellSize(0), shell_boxes,
                           m_coarse_shell.IndexArray().size(), mapped - start,
                           amrex::second() - start);
#endif
}

} // namespace lbm3d
