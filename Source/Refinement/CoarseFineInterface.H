#ifndef LBM3D_COARSE_FINE_INTERFACE_H_
#define LBM3D_COARSE_FINE_INTERFACE_H_

#include "CoarseFineExchange.H"
#include <Distribution.H>

#include <AMReX_BoxArray.H>
#include <AMReX_Geometry.H>
#include <AMReX_GpuContainers.H>
#include <AMReX_FabArray.H>
#include <AMReX_BaseFab.H>

#include <memory>

namespace lbm3d {

class LBM3D;

namespace detail {
// One bit per centered gradient axis, followed by complete fine coverage.
inline constexpr int shell_covered = 1 << AMREX_SPACEDIM;
inline constexpr int shell_gradient_axes = shell_covered - 1;

using ShellMask = amrex::FabArray<amrex::BaseFab<unsigned char>>;
// Fixed FAB addresses remain stable throughout the plan lifetime.
using BoundarySlot = Population*;
struct ShellLayout {
  amrex::IntVect limit = amrex::IntVect(1);
  bool matching_ids = false;
};
struct RestrictionBox {
  amrex::BoxIndexer cells;
  amrex::Long first_group;
  static constexpr int width = 32;
};
} // namespace detail

// Fixed 2:1 volumetric transfer around a fine level. Coarse
// populations are split into eight fine volumes and two fine substeps. The
// coarse interface shell is reconstructed from those fine volumes, including
// D3Q19 face and edge directions near patch corners. Snapshots and scratch
// are limited to the interface: the shell is one parent cell wide and its
// coarse snapshot has two ghost cells for directional donor reads.
class CoarseFineInterface {
public:
  // Both levels describe the same physical domain; fine indices refine the
  // parent domain by 2 in every direction.
  static void ValidateGeometry(amrex::Geometry const& parent,
                               amrex::Geometry const& fine);
  // Check fixed child coverage and the two-cell parent guard before a level
  // allocates its distribution. The constructor applies the same check for
  // callers that build an interface directly.
  static void ValidateLayout(amrex::BoxArray const& parent_boxes,
                             amrex::BoxArray const& fine_boxes,
                             amrex::BoxArray const& coarse_covered);

  CoarseFineInterface(LBM3D& coarse, LBM3D& fine,
                      amrex::BoxArray const& coarse_covered);

  // Record the synchronized coarse/fine step before advancing the coarse level.
  void BeginCoarseStep();
  void SaveCoarseNew();
  // After the first fine step: save its outgoing populations and supply
  // incoming populations for the second fine step.
  void FillFineHalfStep();
  // After the second fine step: save its outgoing populations and supply
  // incoming populations that crossed two fine voxels from coarse sources.
  void FillFineFullStep();
  // Replace coarse shell populations by eight-volume coalescence; each
  // physical direction has one AA storage owner.
  void RestrictFineToCoarse();

  std::size_t FieldBytes() const;
  ArrayCapacity ExchangeCapacity() const {
    return m_exchange->StagingCapacity();
  }
  std::size_t ExchangePinnedBytes() const { return m_exchange->PinnedBytes(); }
  std::size_t ExchangeDeviceBytes() const { return m_exchange->DeviceBytes(); }
  std::size_t PlanDeviceBytes() const {
    return m_exchange->PlanDeviceBytes() +
           m_restriction_boxes.size() * sizeof(detail::RestrictionBox) +
           m_restriction_groups.size() * sizeof(int);
  }
  std::size_t OddLinkCount() const { return m_boundary_slots.size(); }
  std::size_t OddLinkBytes() const {
    return m_boundary_slots.size() * sizeof(detail::BoundarySlot) +
           m_boundary_values.size() * sizeof(Population);
  }

private:
  friend class FixedHierarchyDriver;
  static detail::ShellLayout
  CheckCoverage(amrex::BoxArray const& parent_boxes,
                amrex::BoxArray const& fine_boxes,
                amrex::BoxArray const& coarse_covered);
  // The driver has already validated this exact immutable layout.
  CoarseFineInterface(LBM3D& coarse, LBM3D& fine,
                      amrex::BoxArray const& coarse_covered,
                      detail::PopulationStaging* hierarchy_workspace,
                      detail::ShellLayout layout);
  void InterpolateIncoming(bool full_step);

  LBM3D& m_coarse;
  LBM3D& m_fine;
  DistributionFab m_coarse_shell;
  // The predecessor coverage selects first or second outgoing. Reentry
  // values expire before the second outgoing overwrites their slots.
  DistributionFab m_fine_transfer_stage;
  detail::ShellMask m_shell_mask;
  std::unique_ptr<detail::CoarseFineExchange> m_exchange;
  DistributionFab m_restrict_shell_values;
  // One indexer per local FAB, one FAB id per group shared by 19 directions.
  amrex::Gpu::DeviceVector<detail::RestrictionBox> m_restriction_boxes;
  amrex::Gpu::DeviceVector<int> m_restriction_groups;
  // Only off-FAB physical links that a second forward Halo could overwrite.
  amrex::Gpu::DeviceVector<detail::BoundarySlot> m_boundary_slots;
  amrex::Gpu::DeviceVector<Population> m_boundary_values;
  int m_coarse_step_before = -1;
  bool m_coarse_state_after_even_step = false;
  bool m_coarse_snapshot_saved = false;
  bool m_half_step_saved = false;
  bool m_full_step_saved = false;
};

} // namespace lbm3d

#endif
