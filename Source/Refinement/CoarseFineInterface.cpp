#include <AMReX_BLProfiler.H>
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
ChildIndex(int fine_index) noexcept {
  return fine_index - 2 * CoarseIndex(fine_index);
}

static_assert(CoarseIndex(std::numeric_limits<int>::min()) ==
              std::numeric_limits<int>::min() / 2);
static_assert(ChildIndex(std::numeric_limits<int>::min() + 1) == 1);

// A completed odd AA step has just collided locally into opposite slots.
// A completed even step has just scattered each source's outgoing q to
// source+e_q. Both branches read the same post-collision physical population.
AMREX_GPU_DEVICE AMREX_FORCE_INLINE Real ReadCoarseOutgoing(
    Array4<Population const> const& coarse_state, int source_x, int source_y,
    int source_z, int q, bool coarse_state_after_even_step, Real const* weights,
    int const* cx, int const* cy, int const* cz,
    GpuArray<int, d3q19::ndir> const& opposite) noexcept {
  Population const stored =
      coarse_state_after_even_step
          ? coarse_state(source_x, source_y, source_z, opposite[q])
          : coarse_state(source_x + cx[q], source_y + cy[q], source_z + cz[q],
                         q);
  return DecodePopulation(stored, weights[q]);
}

struct Reconstruction {
  Real mean, dx, dy, dz;

  AMREX_GPU_DEVICE AMREX_FORCE_INLINE Real Child(int x, int y,
                                                 int z) const noexcept {
    return volumetric::Explode(mean, dx, dy, dz, x, y, z);
  }
};

AMREX_GPU_DEVICE AMREX_FORCE_INLINE Reconstruction Reconstruct(
    Array4<Population const> const& coarse_state,
    Array4<int const> const& coarse_gradient_mask, int source_x, int source_y,
    int source_z, int q, bool coarse_state_after_even_step, Real const* weights,
    int const* cx, int const* cy, int const* cz,
    GpuArray<int, d3q19::ndir> const& opposite) noexcept {
  Real const outgoing = ReadCoarseOutgoing(
      coarse_state, source_x, source_y, source_z, q,
      coarse_state_after_even_step, weights, cx, cy, cz, opposite);
  int const axes = coarse_gradient_mask(source_x, source_y, source_z);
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
    Real const left = ReadCoarseOutgoing(
        coarse_state, minus[0], minus[1], minus[2], q,
        coarse_state_after_even_step, weights, cx, cy, cz, opposite);
    Real const right = ReadCoarseOutgoing(
        coarse_state, plus[0], plus[1], plus[2], q,
        coarse_state_after_even_step, weights, cx, cy, cz, opposite);
    gradient[axis] = 0.5 * (right - left);
  }
  volumetric::ProjectGradient(cx[q], cy[q], cz[q], gradient[0], gradient[1],
                              gradient[2]);
  return {outgoing, gradient[0], gradient[1], gradient[2]};
}

} // namespace

void CoarseFineInterface::BeginCoarseStep() {
  BL_PROFILE("LBM.CoarseFineInterface::BeginCoarseStep");
  AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
      m_fine.Step() == 2 * m_coarse.Step(),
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
                    bool full_step, Access::Stencil const& stencil,
                    DistributionFab& stage,
                    DistributionFab const& first_snapshot,
                    DistributionFab const& coarse_shell,
                    iMultiFab const& coarse_gradient,
                    iMultiFab const& fine_valid,
                    bool coarse_state_after_even_step) {
  auto const first_states = first_snapshot.const_arrays();
  Real const* weights = stencil.weights;
  int const* cx = stencil.cx;
  int const* cy = stencil.cy;
  int const* cz = stencil.cz;
  auto const opposite = stencil.opposite;

  auto const incoming_arrays = stage.arrays();
  auto const coarse_states = coarse_shell.const_arrays();
  auto const coarse_gradient_masks = coarse_gradient.const_arrays();
  auto const fine_valid_masks = fine_valid.const_arrays();
  constexpr int tile_size = detail::CoarseFineExchange::tile_size;
  if (tiles.count == 0)
    return;
  ParallelFor<tile_size>(tiles.count * tile_size, [=] AMREX_GPU_DEVICE(
                                                      Long thread) noexcept {
    Long const index = thread / tile_size;
    auto const& tile = index < tiles.local_count
                           ? tiles.local[index]
                           : tiles.remote[index - tiles.local_count];
    int const lane = int(thread % tile_size);
    if (lane >= tile.count)
      return;
    int const local_box = tile.shell_box;
    auto const cell = tile.Cell(lane);
    int const i = cell[0], j = cell[1], k = cell[2];
    // The exchange enumerates A -> B. Interpolate the reverse link B -> A.
    int const q = opposite[tile.q];
    auto const incoming = incoming_arrays[local_box];
    auto const coarse_state = coarse_states[local_box];
    auto const coarse_gradient_mask = coarse_gradient_masks[local_box];
    auto const fine_valid_mask = fine_valid_masks[local_box];
    // At half time the donor is B. At full time it is B-e_q.
    int const x = full_step ? i - cx[q] : i;
    int const y = full_step ? j - cy[q] : j;
    int const z = full_step ? k - cz[q] : k;
    if (full_step && fine_valid_mask(x, y, z) != 0) {
      incoming(i, j, k, tile.q) = first_states[local_box](i, j, k, q);
      return;
    }
    int const source_x = CoarseIndex(x);
    int const source_y = CoarseIndex(y);
    int const source_z = CoarseIndex(z);
    Real const fine_population =
        Reconstruct(coarse_state, coarse_gradient_mask, source_x, source_y,
                    source_z, q, coarse_state_after_even_step, weights, cx, cy,
                    cz, opposite)
            .Child(ChildIndex(x), ChildIndex(y), ChildIndex(z));
    incoming(i, j, k, tile.q) = EncodePopulation(fine_population, weights[q]);
  });
  Gpu::streamSynchronize();
}

} // namespace
void CoarseFineInterface::InterpolateIncoming(bool full_step) {
  LaunchIncoming(m_exchange->Incoming(), full_step, Access::StencilData(m_fine),
                 m_fine_transfer_stage, m_fine_first_step_snapshot,
                 m_coarse_shell, m_coarse_gradient_mask, m_fine_valid_mask,
                 m_coarse_state_after_even_step);
}

void CoarseFineInterface::FillFineHalfStep() {
  BL_PROFILE("LBM.CoarseFineInterface::FillFineHalfStep");
  profile::HostTimer const timer(&profile::Metrics::half_s);
  AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
      m_coarse_snapshot_saved && m_coarse.Step() == m_coarse_step_before + 1 &&
          m_fine.Step() == 2 * m_coarse_step_before + 1,
      "FillFineHalfStep requires the current coarse snapshot and exactly "
      "one completed fine substep.");
  // After an even AA step, source opposite[q] is the first fine
  // post-collision outgoing q. Preserve only the one-coarse-cell shell.
  {
    profile::HostTimer const phase(&profile::Metrics::half_snapshot_s);
    m_exchange->Transfer(detail::FineTransfer::Snapshot, Access::State(m_fine),
                         m_fine_first_step_snapshot);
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
      m_half_step_saved && m_fine.Step() == 2 * m_coarse.Step(),
      "FillFineFullStep requires the half-step transfer and exactly two "
      "completed fine substeps.");
  // Full incoming writes valid A slots, while second outgoing reads only
  // exterior B ghosts of A's FAB. Send incoming first to reuse the stage.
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
          m_fine.Step() == 2 * m_coarse.Step(),
      "RestrictFineToCoarse requires both fine transfers at the matching "
      "coarse and fine time.");
  bool const coarse_state_after_even_step = m_coarse_state_after_even_step;
  auto const stencil = Access::StencilData(m_fine);
  Real const* weights = stencil.weights;
  int const* cx = stencil.cx;
  int const* cy = stencil.cy;
  int const* cz = stencil.cz;
  auto const opposite = stencil.opposite;
  auto const coarse_states = m_coarse_shell.const_arrays();
  auto const coarse_gradient_masks = m_coarse_gradient_mask.const_arrays();
  auto const first_states = m_fine_first_step_snapshot.const_arrays();
  auto const second_states = m_fine_transfer_stage.const_arrays();
  auto const fine_valid_masks = m_fine_valid_mask.const_arrays();
  auto coalesce_population =
      [=] AMREX_GPU_DEVICE(int local_box, int i, int j, int k,
                           int direction) noexcept -> Population {
    auto const coarse_state = coarse_states[local_box];
    auto const coarse_gradient_mask = coarse_gradient_masks[local_box];
    auto const first = first_states[local_box];
    auto const second = second_states[local_box];
    auto const fine_valid_mask = fine_valid_masks[local_box];
    // Entire parents are covered or uncovered. All eight initial sources
    // have the same coverage. The fine mask has two valid ghost layers.
    int const donor_x = i - cx[direction];
    int const donor_y = j - cy[direction];
    int const donor_z = k - cz[direction];
    bool const covered =
        fine_valid_mask(2 * donor_x, 2 * donor_y, 2 * donor_z) != 0;
    // T is uncovered. At least one child's half source stays in T for
    // every direction. An uncovered donor is therefore always needed.
    Reconstruction donor{};
    if (!covered) {
      donor = Reconstruct(coarse_state, coarse_gradient_mask, donor_x, donor_y,
                          donor_z, direction, coarse_state_after_even_step,
                          weights, cx, cy, cz, opposite);
    }
    Real children[8];
    for (int child = 0; child < 8; ++child) {
      int const fine_x = 2 * i + (child & 1);
      int const fine_y = 2 * j + ((child >> 1) & 1);
      int const fine_z = 2 * k + ((child >> 2) & 1);
      IntVect const half_source(AMREX_D_DECL(fine_x - cx[direction],
                                             fine_y - cy[direction],
                                             fine_z - cz[direction]));
      if (fine_valid_mask(half_source[0], half_source[1], half_source[2]) !=
          0) {
        children[child] = DecodePopulation(
            second(fine_x, fine_y, fine_z, direction), weights[direction]);
        continue;
      }
      if (covered) {
        children[child] = DecodePopulation(
            first(fine_x, fine_y, fine_z, direction), weights[direction]);
        continue;
      }
      children[child] =
          donor.Child(child & 1, (child >> 1) & 1, (child >> 2) & 1);
    }
    return EncodePopulation(volumetric::Coalesce(children), weights[direction]);
  };
  // Coalesce every physical direction once on its unshifted shell cell.
  // The eight-child reduction order for each q is unchanged by AA parity.
  auto const outputs = m_restrict_shell_values.arrays();
  // Keep consecutive cells of a direction together for contiguous FAB
  // access. Each thread still reduces its eight children in physical order.
  constexpr int lanes = 32;
  Long const count = static_cast<Long>(m_restriction_cells.size());
  auto const* cells = m_restriction_cells.data();
  Long const groups = (count + lanes - 1) / lanes;
  if (count != 0) {
    ParallelFor<128>(groups * d3q19::ndir * lanes, [=] AMREX_GPU_DEVICE(
                                                       Long thread) noexcept {
      Long const group = thread / lanes;
      Long const index = (group / d3q19::ndir) * lanes + thread % lanes;
      if (index >= count)
        return;
      int const q = int(group % d3q19::ndir);
      auto const cell = cells[index];
      outputs[cell.local_box](cell.i, cell.j, cell.k, q) =
          coalesce_population(cell.local_box, cell.i, cell.j, cell.k, q);
    });
  }
  // The first halo preceded physical closure. Restriction refreshes ghosts
  // from valid slots that do not contain the receiving FAB's extrapolation.
  // Capture before the existing stream fence. Replaying the boundary here
  // could instead sample a donor already changed by restriction.
  auto const preserve_links = [&](bool restore) {
    auto state = Access::State(m_coarse).arrays();
    profile::StreamTimer const timing(restore
                                          ? &profile::Metrics::odd_restore_ms
                                          : &profile::Metrics::odd_save_ms);
    auto const* slots = m_boundary_slots.data();
    auto* values = m_boundary_values.data();
    ParallelFor(static_cast<Long>(m_boundary_slots.size()),
                [=] AMREX_GPU_DEVICE(Long n) noexcept {
                  auto const link = slots[n];
                  auto& slot = state[link.local_box](link.i, link.j, link.k,
                                                     link.component);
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
