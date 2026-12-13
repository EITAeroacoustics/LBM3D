#include <AMReX_BLProfiler.H>
#include "CoarseFineBoundary.H"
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

AMREX_GPU_DEVICE AMREX_FORCE_INLINE Real CoarseGradient(
    Array4<Population const> const& coarse_state,
    Array4<int const> const& coarse_valid_mask,
    Array4<int const> const& coarse_donor_mask,
    Array4<int const> const& coarse_gradient_mask, Box const& mask_box,
    int source_x, int source_y, int source_z, int q, int axis,
    bool coarse_state_after_even_step, Real outgoing, Real const* weights,
    int const* cx, int const* cy, int const* cz,
    GpuArray<int, d3q19::ndir> const& opposite) noexcept {
  IntVect minus(AMREX_D_DECL(source_x, source_y, source_z));
  IntVect plus = minus;
  --minus[axis];
  ++plus[axis];
  IntVect minus_storage = minus;
  IntVect plus_storage = plus;
  if (!coarse_state_after_even_step) {
    IntVect const q_shift(AMREX_D_DECL(cx[q], cy[q], cz[q]));
    minus_storage += q_shift;
    plus_storage += q_shift;
  }
  bool const has_minus =
      mask_box.contains(minus) && mask_box.contains(minus_storage) &&
      coarse_gradient_mask(minus[0], minus[1], minus[2]) != 0 &&
      coarse_donor_mask(minus[0], minus[1], minus[2]) != 0 &&
      coarse_valid_mask(minus_storage[0], minus_storage[1], minus_storage[2]) !=
          0;
  bool const has_plus =
      mask_box.contains(plus) && mask_box.contains(plus_storage) &&
      coarse_gradient_mask(plus[0], plus[1], plus[2]) != 0 &&
      coarse_donor_mask(plus[0], plus[1], plus[2]) != 0 &&
      coarse_valid_mask(plus_storage[0], plus_storage[1], plus_storage[2]) != 0;
  if (has_minus && has_plus) {
    Real const left = ReadCoarseOutgoing(
        coarse_state, minus[0], minus[1], minus[2], q,
        coarse_state_after_even_step, weights, cx, cy, cz, opposite);
    Real const right = ReadCoarseOutgoing(
        coarse_state, plus[0], plus[1], plus[2], q,
        coarse_state_after_even_step, weights, cx, cy, cz, opposite);
    return 0.5 * (right - left);
  }
  if (has_plus) {
    Real const right = ReadCoarseOutgoing(
        coarse_state, plus[0], plus[1], plus[2], q,
        coarse_state_after_even_step, weights, cx, cy, cz, opposite);
    return right - outgoing;
  }
  if (has_minus) {
    Real const left = ReadCoarseOutgoing(
        coarse_state, minus[0], minus[1], minus[2], q,
        coarse_state_after_even_step, weights, cx, cy, cz, opposite);
    return outgoing - left;
  }
  return 0.0;
}

struct Reconstruction {
  Real mean, dx, dy, dz;

  AMREX_GPU_DEVICE AMREX_FORCE_INLINE Real Child(int x, int y,
                                                 int z) const noexcept {
    return volumetric::Explode(mean, dx, dy, dz, x, y, z);
  }
};

AMREX_GPU_DEVICE AMREX_FORCE_INLINE Reconstruction
Reconstruct(Array4<Population const> const& coarse_state,
            Array4<int const> const& coarse_valid_mask,
            Array4<int const> const& coarse_donor_mask,
            Array4<int const> const& coarse_gradient_mask, Box const& mask_box,
            int source_x, int source_y, int source_z, int q,
            bool coarse_state_after_even_step, Real const* weights,
            int const* cx, int const* cy, int const* cz,
            GpuArray<int, d3q19::ndir> const& opposite) noexcept {
  Real const outgoing = ReadCoarseOutgoing(
      coarse_state, source_x, source_y, source_z, q,
      coarse_state_after_even_step, weights, cx, cy, cz, opposite);
  Real gradient_x = CoarseGradient(
      coarse_state, coarse_valid_mask, coarse_donor_mask, coarse_gradient_mask,
      mask_box, source_x, source_y, source_z, q, 0,
      coarse_state_after_even_step, outgoing, weights, cx, cy, cz, opposite);
  Real gradient_y = CoarseGradient(
      coarse_state, coarse_valid_mask, coarse_donor_mask, coarse_gradient_mask,
      mask_box, source_x, source_y, source_z, q, 1,
      coarse_state_after_even_step, outgoing, weights, cx, cy, cz, opposite);
  Real gradient_z = CoarseGradient(
      coarse_state, coarse_valid_mask, coarse_donor_mask, coarse_gradient_mask,
      mask_box, source_x, source_y, source_z, q, 2,
      coarse_state_after_even_step, outgoing, weights, cx, cy, cz, opposite);
  volumetric::LimitSlopesForPositiveChildren(outgoing, gradient_x, gradient_y,
                                             gradient_z);
  return {outgoing, gradient_x, gradient_y, gradient_z};
}

} // namespace

void CoarseFineBoundary::BeginCoarseStep() {
  BL_PROFILE("LBM.CoarseFineBoundary::BeginCoarseStep");
  AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
      m_fine.Step() == 2 * m_coarse.Step(),
      "Coarse and fine AA levels must start each coarse step synchronized.");
  m_coarse_step_before = m_coarse.Step();
  m_coarse_snapshot_saved = false;
  m_half_step_saved = false;
  m_full_step_saved = false;
}

void CoarseFineBoundary::SaveCoarseNew() {
  BL_PROFILE("LBM.CoarseFineBoundary::SaveCoarseNew");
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
void LaunchIncoming(
    bool full_step, Access::Stencil const& stencil, DistributionFab& stage,
    DistributionFab const& first_snapshot, DistributionFab const& coarse_shell,
    iMultiFab const& coarse_valid, iMultiFab const& coarse_donor,
    iMultiFab const& coarse_gradient, iMultiFab const& fine_valid,
    bool coarse_state_after_even_step) {
  auto const first_states = first_snapshot.const_arrays();
  Real const* weights = stencil.weights;
  int const* cx = stencil.cx;
  int const* cy = stencil.cy;
  int const* cz = stencil.cz;
  auto const opposite = stencil.opposite;

  auto const incoming_arrays = stage.arrays();
  auto const coarse_states = coarse_shell.const_arrays();
  auto const coarse_valid_masks = coarse_valid.const_arrays();
  auto const coarse_donor_masks = coarse_donor.const_arrays();
  auto const coarse_gradient_masks = coarse_gradient.const_arrays();
  auto const fine_valid_masks = fine_valid.const_arrays();
  ParallelFor(stage, [=] AMREX_GPU_DEVICE(int local_box, int i, int j,
                                          int k) noexcept {
    auto const incoming = incoming_arrays[local_box];
    auto const coarse_state = coarse_states[local_box];
    auto const coarse_valid_mask = coarse_valid_masks[local_box];
    auto const coarse_donor_mask = coarse_donor_masks[local_box];
    auto const coarse_gradient_mask = coarse_gradient_masks[local_box];
    auto const fine_valid_mask = fine_valid_masks[local_box];
    Box const coarse_mask_box(coarse_donor_mask);
    Box const fine_mask_box(fine_valid_mask);
    for (int q = 1; q < d3q19::ndir; ++q) {
      IntVect const target(AMREX_D_DECL(i + cx[q], j + cy[q], k + cz[q]));
      if (!fine_mask_box.contains(target) ||
          fine_valid_mask(target[0], target[1], target[2]) == 0)
        continue;
      // At half time the donor is B. At full time it is B-e_q.
      int const x = full_step ? i - cx[q] : i;
      int const y = full_step ? j - cy[q] : j;
      int const z = full_step ? k - cz[q] : k;
      if (full_step && fine_valid_mask(x, y, z) != 0) {
        incoming(i, j, k, opposite[q]) = first_states[local_box](i, j, k, q);
        continue;
      }
      int const source_x = CoarseIndex(x);
      int const source_y = CoarseIndex(y);
      int const source_z = CoarseIndex(z);
      Real const fine_population =
          Reconstruct(coarse_state, coarse_valid_mask, coarse_donor_mask,
                      coarse_gradient_mask, coarse_mask_box, source_x, source_y,
                      source_z, q, coarse_state_after_even_step, weights, cx,
                      cy, cz, opposite)
              .Child(ChildIndex(x), ChildIndex(y), ChildIndex(z));
      incoming(i, j, k, opposite[q]) =
          EncodePopulation(fine_population, weights[q]);
    }
  });
  Gpu::streamSynchronize();
}

} // namespace
void CoarseFineBoundary::InterpolateIncoming(bool full_step) {
  LaunchIncoming(full_step, Access::StencilData(m_fine), m_fine_transfer_stage,
                 m_fine_first_step_snapshot, m_coarse_shell,
                 m_coarse_valid_mask, m_coarse_donor_mask,
                 m_coarse_gradient_mask, m_fine_valid_mask,
                 m_coarse_state_after_even_step);
}

void CoarseFineBoundary::FillFineHalfStep() {
  BL_PROFILE("LBM.CoarseFineBoundary::FillFineHalfStep");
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

void CoarseFineBoundary::FillFineFullStep() {
  BL_PROFILE("LBM.CoarseFineBoundary::FillFineFullStep");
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

void CoarseFineBoundary::RestrictFineToCoarse() {
  BL_PROFILE("LBM.CoarseFineBoundary::RestrictFineToCoarse");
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
  auto const coarse_valid_masks = m_coarse_valid_mask.const_arrays();
  auto const coarse_donor_masks = m_coarse_donor_mask.const_arrays();
  auto const coarse_gradient_masks = m_coarse_gradient_mask.const_arrays();
  auto const first_states = m_fine_first_step_snapshot.const_arrays();
  auto const second_states = m_fine_transfer_stage.const_arrays();
  auto const fine_valid_masks = m_fine_valid_mask.const_arrays();
  auto coalesce_population =
      [=] AMREX_GPU_DEVICE(int local_box, int i, int j, int k,
                           int direction) noexcept -> Population {
    auto const coarse_state = coarse_states[local_box];
    auto const coarse_valid_mask = coarse_valid_masks[local_box];
    auto const coarse_donor_mask = coarse_donor_masks[local_box];
    auto const coarse_gradient_mask = coarse_gradient_masks[local_box];
    auto const first = first_states[local_box];
    auto const second = second_states[local_box];
    auto const fine_valid_mask = fine_valid_masks[local_box];
    Box const coarse_mask_box(coarse_donor_mask);
    Box const fine_mask_box(fine_valid_mask);
    // All eight initial sources lie in the same parent T-e_q. Reconstruct
    // once, lazily: covered donors have no coarse children to read.
    Reconstruction donor{};
    bool ready = false;
    Real children[8];
    for (int child = 0; child < 8; ++child) {
      int const fine_x = 2 * i + (child & 1);
      int const fine_y = 2 * j + ((child >> 1) & 1);
      int const fine_z = 2 * k + ((child >> 2) & 1);
      IntVect const half_source(AMREX_D_DECL(fine_x - cx[direction],
                                             fine_y - cy[direction],
                                             fine_z - cz[direction]));
      if (fine_mask_box.contains(half_source) &&
          fine_valid_mask(half_source[0], half_source[1], half_source[2]) !=
              0) {
        children[child] = DecodePopulation(
            second(fine_x, fine_y, fine_z, direction), weights[direction]);
        continue;
      }
      IntVect const initial_source(AMREX_D_DECL(fine_x - 2 * cx[direction],
                                                fine_y - 2 * cy[direction],
                                                fine_z - 2 * cz[direction]));
      if (fine_mask_box.contains(initial_source) &&
          fine_valid_mask(initial_source[0], initial_source[1],
                          initial_source[2]) != 0) {
        children[child] = DecodePopulation(
            first(fine_x, fine_y, fine_z, direction), weights[direction]);
        continue;
      }
      if (!ready) {
        donor = Reconstruct(
            coarse_state, coarse_valid_mask, coarse_donor_mask,
            coarse_gradient_mask, coarse_mask_box, i - cx[direction],
            j - cy[direction], k - cz[direction], direction,
            coarse_state_after_even_step, weights, cx, cy, cz, opposite);
        ready = true;
      }
      children[child] =
          donor.Child(child & 1, (child >> 1) & 1, (child >> 2) & 1);
    }
    return EncodePopulation(volumetric::Coalesce(children), weights[direction]);
  };
  // Coalesce every physical direction once on its unshifted shell cell.
  // The eight-child reduction order for each q is unchanged by AA parity.
  auto const outputs = m_restrict_shell_values.arrays();
  ParallelFor(
      m_restrict_shell_values,
      [=] AMREX_GPU_DEVICE(int local_box, int i, int j, int k) noexcept {
        auto const output = outputs[local_box];
        for (int q = 0; q < d3q19::ndir; ++q) {
          output(i, j, k, q) = coalesce_population(local_box, i, j, k, q);
        }
      });
  Gpu::streamSynchronize();
  if (!coarse_state_after_even_step) {
    Access::State(m_coarse).ParallelCopy(m_restrict_shell_values, 0, 0,
                                         d3q19::ndir, 0, 0);
  } else {
    m_exchange->Transfer(detail::FineTransfer::ShiftedRestriction,
                         Access::State(m_coarse), m_restrict_shell_values);
    Access::RefreshHaloAfterEvenStep(m_coarse);
  }
}

} // namespace lbm3d
