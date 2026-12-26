#include <AMReX_BLProfiler.H>
#include <FixedLevelClock.H>
#include "CoarseFineInterface.H"
#include <MpiProfile.H>
#include "CoarseFineStateAccess.H"
#include "VolumetricTransfer.H"

#include <Distribution.H>
#include <LBM3D.H>

#include <AMReX_Gpu.H>
#include <AMReX_GpuLaunch.H>

#include <limits>

using namespace amrex;

namespace lbm3d {

using Access = detail::CoarseFineStateAccess;

namespace {

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE constexpr int
CoarseIndex(int fine_index) noexcept {
  int const quotient = fine_index / 2;
  return quotient - (fine_index < 0 && fine_index % 2 != 0);
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE constexpr int
ChildIndex(int fine_index, int parent) noexcept {
  return fine_index - 2 * parent;
}

static_assert(CoarseIndex(std::numeric_limits<int>::min()) ==
              std::numeric_limits<int>::min() / 2);
static_assert(ChildIndex(std::numeric_limits<int>::min() + 1,
                         std::numeric_limits<int>::min() / 2) == 1);

// A completed odd AA step has just collided locally into opposite slots.
// A completed even step has just scattered each source's outgoing q to
// source+e_q. Both branches read the same post-collision physical population.
AMREX_GPU_DEVICE AMREX_FORCE_INLINE Real ReadCoarseOutgoing(
    Array4<Population const> const& coarse_state, int source_x, int source_y,
    int source_z, int q, bool coarse_state_after_even_step,
    detail::PopulationStencil const* stencil) noexcept {
  Population const stored =
      coarse_state_after_even_step
          ? coarse_state(source_x, source_y, source_z, stencil->opposite[q])
          : coarse_state(source_x + stencil->cx[q], source_y + stencil->cy[q],
                         source_z + stencil->cz[q], q);
  return DecodePopulation(stored, stencil->weights[q]);
}

struct Reconstruction {
  Real mean, dx, dy, dz;

  AMREX_GPU_DEVICE AMREX_FORCE_INLINE Real Child(int x, int y,
                                                 int z) const noexcept {
    return volumetric::Explode(mean, dx, dy, dz, x, y, z);
  }
};

AMREX_GPU_DEVICE AMREX_FORCE_INLINE Reconstruction Reconstruct(
    Array4<Population const> const& coarse_state, int source_mask, int source_x,
    int source_y, int source_z, int q, bool coarse_state_after_even_step,
    detail::PopulationStencil const* stencil) noexcept {
  Real const outgoing =
      ReadCoarseOutgoing(coarse_state, source_x, source_y, source_z, q,
                         coarse_state_after_even_step, stencil);
  int const axes = source_mask & detail::shell_gradient_axes;
  if (!axes || q == 0)
    return {outgoing, 0, 0, 0};
  Real gradient[3]{};
  for (int axis = 0; axis < 3; ++axis) {
    if (!(axes & (1 << axis)))
      continue;
    IntVect minus(source_x, source_y, source_z);
    IntVect plus = minus;
    --minus[axis];
    ++plus[axis];
    Real const left =
        ReadCoarseOutgoing(coarse_state, minus[0], minus[1], minus[2], q,
                           coarse_state_after_even_step, stencil);
    Real const right =
        ReadCoarseOutgoing(coarse_state, plus[0], plus[1], plus[2], q,
                           coarse_state_after_even_step, stencil);
    gradient[axis] = 0.5 * (right - left);
  }
  volumetric::ProjectGradient(stencil->cx[q], stencil->cy[q], stencil->cz[q],
                              gradient[0], gradient[1], gradient[2]);
  return {outgoing, gradient[0], gradient[1], gradient[2]};
}

} // namespace

void CoarseFineInterface::BeginCoarseStep() {
  BL_PROFILE("LBM.CoarseFineInterface::BeginCoarseStep");
  AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
      m_fine.Step() == detail::LevelStep(m_coarse.Step(), 1),
      "Coarse and fine AA levels must start each coarse step synchronized.");
  m_coarse_step_before = m_coarse.Step();
  m_coarse_snapshot_saved = false;
  m_half_step_saved = false;
  m_full_step_saved = false;
}

void CoarseFineInterface::SaveCoarseNew() {
  BL_PROFILE("LBM.CoarseFineInterface::SaveCoarseNew");
  profile::HostTimer const timer(&profile::Metrics::snapshot_s);
  AMREX_ALWAYS_ASSERT_WITH_MESSAGE(m_coarse.Step() == m_coarse_step_before + 1,
                                   "SaveCoarseNew requires one completed "
                                   "coarse step after BeginCoarseStep.");
  m_coarse_state_after_even_step = (m_coarse.Step() % 2) != 0;
  m_exchange->Transfer(detail::FineTransfer::CoarseSnapshot,
                       Access::State(m_coarse), m_coarse_shell);
  m_coarse_snapshot_saved = true;
}

namespace {
void LaunchIncoming(detail::CoarseFineExchange::IncomingTiles tiles,
                    bool full_step, detail::PopulationStencil const* stencil,
                    DistributionFab& fine, Population* packed,
                    DistributionFab const& first_snapshot,
                    DistributionFab const& coarse_shell,
                    detail::ShellMask const& mask,
                    bool coarse_state_after_even_step) {
  auto const first_states = first_snapshot.const_arrays();

  auto const fine_arrays = fine.arrays();
  auto const coarse_states = coarse_shell.const_arrays();
  auto const shell_masks = mask.const_arrays();
  constexpr int tile_size = detail::CoarseFineExchange::tile_size;
  if (tiles.count == 0)
    return;
  ParallelFor<tile_size>(tiles.count * tile_size, [=] AMREX_GPU_DEVICE(
                                                      Long thread) noexcept {
    Long const index = thread / tile_size;
    auto const& tile = index < tiles.local_count
                           ? tiles.local[index]
                           : tiles.remote[index - tiles.local_count];
    // Adjacent children in an aligned row share a donor, direction
    // and mask. Each pair stays inside one tile and one destination.
    // A shifted full-step donor can break alignment independently.
    static_assert(tile_size % 2 == 0);
    int const axis = tile.nx > 1 ? 0 : tile.ny > 1 ? 1 : 2;
    int const length = axis == 0 ? tile.nx : axis == 1 ? tile.ny : tile.count;
    bool const paired =
        length % 2 == 0 && tile.count % 2 == 0 &&
        (tile.lo[axis] % 2 == 0) == (!full_step || tile.Delta(axis) == 0);
    int const lane = int(thread % tile_size) * (paired ? 2 : 1);
    if (lane >= tile.count)
      return;
    int const local_box = tile.shell_box;
    auto const cell = tile.Cell(lane);
    int const i = cell[0], j = cell[1], k = cell[2];
    // The exchange enumerates A -> B. Interpolate the reverse link B -> A.
    int const q = tile.opposite;
    auto const coarse_state = coarse_states[local_box];
    auto const shell_mask = shell_masks[local_box];
    // The half-step donor is B. At full time B - e_q = B + e_tile.
    int const x = full_step ? i + tile.Delta(0) : i;
    int const y = full_step ? j + tile.Delta(1) : j;
    int const z = full_step ? k + tile.Delta(2) : k;
    int const source_x = CoarseIndex(x);
    int const source_y = CoarseIndex(y);
    int const source_z = CoarseIndex(z);
    int const source_mask = shell_mask(source_x, source_y, source_z);
    bool const snapshot = full_step && (source_mask & detail::shell_covered);
    Reconstruction reconstruction{};
    if (!snapshot)
      reconstruction =
          Reconstruct(coarse_state, source_mask, source_x, source_y, source_z,
                      q, coarse_state_after_even_step, stencil);
    IntVect child(ChildIndex(x, source_x), ChildIndex(y, source_y),
                  ChildIndex(z, source_z));
    auto target = cell;
    for (int n = 0; n < (paired ? 2 : 1); ++n) {
      if (n) {
        ++target[axis];
        ++child[axis];
      }
      Population const value =
          snapshot
              ? first_states[local_box](target, detail::FineStageComponent(q))
              : EncodePopulation(
                    reconstruction.Child(child[0], child[1], child[2]),
                    stencil->weights[q]);
      if (index >= tiles.local_count)
        packed[tile.offset + lane + n] = value;
      else if (full_step) {
        IntVect const a(target[0] - tile.Delta(0), target[1] - tile.Delta(1),
                        target[2] - tile.Delta(2));
        fine_arrays[tile.level_box](a, q) = value;
      } else
        fine_arrays[tile.level_box](target, tile.q) = value;
    }
  });
  // Transfer posts receives first. Its same-stream D2H and final fence
  // order both destinations. Keep the separate timing window when profiling.
  if (profile::current)
    Gpu::streamSynchronize();
}

} // namespace
void CoarseFineInterface::InterpolateIncoming(bool full_step) {
  LaunchIncoming(m_exchange->Incoming(), full_step, Access::StencilData(m_fine),
                 Access::State(m_fine), m_exchange->IncomingBuffer(),
                 m_fine_transfer_stage, m_coarse_shell, m_shell_mask,
                 m_coarse_state_after_even_step);
}

void CoarseFineInterface::FillFineHalfStep() {
  BL_PROFILE("LBM.CoarseFineInterface::FillFineHalfStep");
  profile::HostTimer const timer(&profile::Metrics::half_s);
  AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
      m_coarse_snapshot_saved && m_coarse.Step() == m_coarse_step_before + 1 &&
          m_fine.Step() == detail::LevelStep(m_coarse_step_before, 1) + 1,
      "FillFineHalfStep requires the current coarse snapshot and exactly "
      "one completed fine substep.");
  // After an even AA step, source opposite[q] is the first fine
  // post-collision outgoing q. Preserve only the one-coarse-cell shell.
  {
    profile::HostTimer const phase(&profile::Metrics::half_snapshot_s);
    m_exchange->Transfer(detail::FineTransfer::Snapshot, Access::State(m_fine),
                         m_fine_transfer_stage);
  }
  {
    profile::HostTimer const phase(&profile::Metrics::half_interpolate_s);
    InterpolateIncoming(false);
  }
  {
    profile::HostTimer const phase(&profile::Metrics::half_return_s);
    m_exchange->Transfer(detail::FineTransfer::HalfIncoming,
                         Access::State(m_fine), m_fine_transfer_stage);
  }
  m_half_step_saved = true;
}

void CoarseFineInterface::FillFineFullStep() {
  BL_PROFILE("LBM.CoarseFineInterface::FillFineFullStep");
  profile::HostTimer const timer(&profile::Metrics::full_s);
  AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
      m_half_step_saved &&
          m_fine.Step() == detail::LevelStep(m_coarse.Step(), 1),
      "FillFineFullStep requires the half-step transfer and exactly two "
      "completed fine substeps.");
  // Full incoming writes valid A slots, while second outgoing reads only
  // exterior B ghosts of A's FAB. Consume all reentry values first.
  // A second outgoing at (B,q) requires B-e_q inside the fine level.
  // A first value needed for restriction requires B-e_q outside it.
  {
    profile::HostTimer const phase(&profile::Metrics::full_in_s);
    InterpolateIncoming(true);
    m_exchange->Transfer(detail::FineTransfer::FullIncoming,
                         Access::State(m_fine), m_fine_transfer_stage);
  }
  {
    profile::HostTimer const phase(&profile::Metrics::full_out_s);
    m_exchange->Transfer(detail::FineTransfer::SecondOutgoing,
                         Access::State(m_fine), m_fine_transfer_stage);
  }
  m_full_step_saved = true;
}

void CoarseFineInterface::RestrictFineToCoarse() {
  BL_PROFILE("LBM.CoarseFineInterface::RestrictFineToCoarse");
  profile::HostTimer const timer(&profile::Metrics::restrict_s);
  AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
      m_half_step_saved && m_full_step_saved &&
          m_fine.Step() == detail::LevelStep(m_coarse.Step(), 1),
      "RestrictFineToCoarse requires both fine transfers at the matching "
      "coarse and fine time.");
  bool const coarse_state_after_even_step = m_coarse_state_after_even_step;
  auto const stencil = Access::StencilData(m_fine);
  auto const coarse_states = m_coarse_shell.const_arrays();
  auto const shell_masks = m_shell_mask.const_arrays();
  auto const outgoing_states = m_fine_transfer_stage.const_arrays();
  auto coalesce_population =
      [=] AMREX_GPU_DEVICE(int local_box, int i, int j, int k,
                           int direction) noexcept -> Population {
    auto const coarse_state = coarse_states[local_box];
    auto const shell_mask = shell_masks[local_box];
    auto const outgoing = outgoing_states[local_box];
    // ValidateLayout requires all eight initial sources to share coverage.
    int const cx = stencil->cx[direction];
    int const cy = stencil->cy[direction];
    int const cz = stencil->cz[direction];
    int const donor_x = i - cx;
    int const donor_y = j - cy;
    int const donor_z = k - cz;
    int const donor_mask = shell_mask(donor_x, donor_y, donor_z);
    bool const covered = (donor_mask & detail::shell_covered) != 0;
    // T is uncovered. At least one child's half source stays in T for
    // every direction. An uncovered donor is therefore always needed.
    Reconstruction donor{};
    if (!covered) {
      donor = Reconstruct(coarse_state, donor_mask, donor_x, donor_y, donor_z,
                          direction, coarse_state_after_even_step, stencil);
    }
    // Child bits 0,1,2 select x,y,z. A positive velocity crosses from
    // the low child, a negative velocity from the high child. Crossing
    // neither axis stays in T and crossing both reaches the known donor.
    unsigned use_fine = covered ? 0xffu : 0u;
    if (!covered && (cx != 0) + (cy != 0) + (cz != 0) == 2) {
      // D3Q19 diagonals have just two intermediate parent cells.
      unsigned const cross_x = cx > 0 ? 0x55u : 0xaau;
      unsigned const cross_y = cy > 0 ? 0x33u : 0xccu;
      unsigned const cross_z = cz > 0 ? 0x0fu : 0xf0u;
      unsigned const first = cx ? cross_x : cross_y;
      unsigned const second = cz ? cross_z : cross_y;
      int const a = shell_mask(donor_x, cx ? j : donor_y, k);
      int const b = shell_mask(i, cz ? j : donor_y, donor_z);
      if (a & detail::shell_covered)
        use_fine |= first & ~second;
      if (b & detail::shell_covered)
        use_fine |= second & ~first;
    }
    Real children[8];
    for (int child = 0; child < 8; ++child) {
      int const fine_x = 2 * i + (child & 1);
      int const fine_y = 2 * j + ((child >> 1) & 1);
      int const fine_z = 2 * k + ((child >> 2) & 1);
      // If the original parent is covered, the half source selects
      // either the saved first value or the second outgoing in the same
      // slot. Otherwise only a covered half source needs that slot.
      if (use_fine & (1u << child)) {
        children[child] =
            DecodePopulation(outgoing(fine_x, fine_y, fine_z,
                                      detail::FineStageComponent(direction)),
                             stencil->weights[direction]);
        continue;
      }
      children[child] =
          donor.Child(child & 1, (child >> 1) & 1, (child >> 2) & 1);
    }
    return EncodePopulation(volumetric::Coalesce(children),
                            stencil->weights[direction]);
  };
  // Coalesce every physical direction once on its unshifted shell cell.
  // The eight-child reduction order for each q is unchanged by AA parity.
  auto const outputs = m_restrict_shell_values.arrays();
  // Keep consecutive cells of a direction together for contiguous FAB
  // access. Each thread still reduces its eight children in physical order.
  constexpr int lanes = detail::RestrictionBox::width;
  auto const* boxes = m_restriction_boxes.data();
  auto const* groups = m_restriction_groups.data();
  Long const count = m_restriction_groups.size();
  if (count) {
    ParallelFor<128>(count * d3q19::ndir * lanes,
                     [=] AMREX_GPU_DEVICE(Long thread) noexcept {
                       Long const group = thread / lanes;
                       Long const row = group / d3q19::ndir;
                       int const local = groups[row];
                       auto const& box = boxes[local];
                       Long const index =
                           (row - box.first_group) * lanes + thread % lanes;
                       if (index >= Long(box.cells.numPts()))
                         return;
                       auto const [i, j, k] = box.cells(index);
                       int const q = group % d3q19::ndir;
                       outputs[local](i, j, k, q) =
                           coalesce_population(local, i, j, k, q);
                     });
  }
  // The first halo preceded physical closure. Restriction refreshes ghosts
  // from valid slots that do not contain the receiving FAB's extrapolation.
  // Capture before the existing stream fence. Replaying the boundary here
  // could instead sample a donor already changed by restriction.
  auto const preserve_links = [&](bool restore) {
    profile::StreamTimer const timing(restore
                                          ? &profile::Metrics::odd_restore_ms
                                          : &profile::Metrics::odd_save_ms);
    auto const* slots = m_boundary_slots.data();
    auto* values = m_boundary_values.data();
    ParallelFor(static_cast<Long>(m_boundary_slots.size()),
                [=] AMREX_GPU_DEVICE(Long n) noexcept {
                  auto& slot = *slots[n];
                  if (restore)
                    slot = values[n];
                  else
                    values[n] = slot;
                });
  };
  bool const preserve =
      coarse_state_after_even_step && !m_boundary_slots.empty();
  if (preserve) {
    if (auto* stats = profile::current) {
      stats->odd_link_updates += OddLinkCount();
      stats->odd_link_bytes = OddLinkBytes();
    }
    preserve_links(false);
  }
  Gpu::streamSynchronize();
  if (preserve && profile::current)
    profile::CollectStreamTimers();
  if (!coarse_state_after_even_step) {
    Access::State(m_coarse).ParallelCopy(m_restrict_shell_values, 0, 0,
                                         d3q19::ndir, 0, 0);
  } else {
    m_exchange->Transfer(detail::FineTransfer::ShiftedRestriction,
                         Access::State(m_coarse), m_restrict_shell_values);
    Access::RefreshHaloAfterEvenStep(m_coarse);
    if (preserve) {
      preserve_links(true);
      {
        profile::HostTimer const wait(&profile::Metrics::odd_restore_wait_s);
        Gpu::streamSynchronize();
      }
      if (profile::current)
        profile::CollectStreamTimers();
    }
  }
}

} // namespace lbm3d
