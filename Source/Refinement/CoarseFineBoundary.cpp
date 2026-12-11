#include "CoarseFineBoundary.H"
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

AMREX_GPU_DEVICE AMREX_FORCE_INLINE Real ExplodeCoarseOutgoing(
    Array4<Population const> const& coarse_state,
    Array4<int const> const& coarse_valid_mask,
    Array4<int const> const& coarse_donor_mask,
    Array4<int const> const& coarse_gradient_mask, Box const& mask_box,
    int source_x, int source_y, int source_z, int q, int child_x, int child_y,
    int child_z, bool coarse_state_after_even_step, Real const* weights,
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
  return volumetric::Explode(outgoing, gradient_x, gradient_y, gradient_z,
                             child_x, child_y, child_z);
}

} // namespace

void CoarseFineBoundary::BeginCoarseStep() {
  AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
      m_fine.Step() == 2 * m_coarse.Step(),
      "Coarse and fine AA levels must start each coarse step synchronized.");
  m_coarse_step_before = m_coarse.Step();
  m_coarse_snapshot_saved = false;
  m_half_step_saved = false;
  m_full_step_saved = false;
}

void CoarseFineBoundary::SaveCoarseNew() {
  AMREX_ALWAYS_ASSERT_WITH_MESSAGE(m_coarse.Step() == m_coarse_step_before + 1,
                                   "SaveCoarseNew requires one completed "
                                   "coarse step after BeginCoarseStep.");
  m_coarse_state_after_even_step = (m_coarse.Step() % 2) != 0;
  m_coarse_shell.ParallelCopy(Access::State(m_coarse), 0, 0, d3q19::ndir, 0, 2);
  m_coarse_snapshot_saved = true;
}

void CoarseFineBoundary::FillFineHalfStep() {
  AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
      m_coarse_snapshot_saved && m_coarse.Step() == m_coarse_step_before + 1 &&
          m_fine.Step() == 2 * m_coarse_step_before + 1,
      "FillFineHalfStep requires the current coarse snapshot and exactly "
      "one completed fine substep.");
  // After an even AA step, source opposite[q] is the first fine
  // post-collision outgoing q. Preserve only the one-coarse-cell shell.
  m_fine_first_step_snapshot.ParallelCopy(Access::State(m_fine), 0, 0,
                                          d3q19::ndir, 0, 2);
  m_half_step_saved = true;

  auto const stencil = Access::StencilData(m_fine);
  Real const* weights = stencil.weights;
  int const* cx = stencil.cx;
  int const* cy = stencil.cy;
  int const* cz = stencil.cz;
  auto const opposite = stencil.opposite;
  bool const coarse_state_after_even_step = m_coarse_state_after_even_step;
  // This shell doubles as temporary incoming storage until the second fine
  // step. Copy from its valid cells into the fine patch's exterior ghost.
  DistributionFab& stage = m_fine_transfer_stage;
  auto const incoming_arrays = stage.arrays();
  auto const coarse_states = m_coarse_shell.const_arrays();
  auto const coarse_valid_masks = m_coarse_valid_mask.const_arrays();
  auto const coarse_donor_masks = m_coarse_donor_mask.const_arrays();
  auto const coarse_gradient_masks = m_coarse_gradient_mask.const_arrays();
  auto const fine_valid_masks = m_fine_valid_mask.const_arrays();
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
    int const source_x = CoarseIndex(i);
    int const source_y = CoarseIndex(j);
    int const source_z = CoarseIndex(k);
    for (int q = 0; q < d3q19::ndir; ++q) {
      IntVect const target(AMREX_D_DECL(i + cx[q], j + cy[q], k + cz[q]));
      if (!fine_mask_box.contains(target) ||
          fine_valid_mask(target[0], target[1], target[2]) == 0) {
        incoming(i, j, k, opposite[q]) = Population(0);
        continue;
      }
      // A fine source across a one-cell gap reaches this virtual cell only
      // after the first substep; its value enters the fine target at full step.
      Real const fine_population = ExplodeCoarseOutgoing(
          coarse_state, coarse_valid_mask, coarse_donor_mask,
          coarse_gradient_mask, coarse_mask_box, source_x, source_y, source_z,
          q, ChildIndex(i), ChildIndex(j), ChildIndex(k),
          coarse_state_after_even_step, weights, cx, cy, cz, opposite);
      incoming(i, j, k, opposite[q]) =
          EncodePopulation(fine_population, weights[q]);
    }
  });
  Gpu::streamSynchronize();
  Access::State(m_fine).ParallelCopy(stage, 0, 0, d3q19::ndir, 0, 1);
}

void CoarseFineBoundary::FillFineFullStep() {
  AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
      m_half_step_saved && m_fine.Step() == 2 * m_coarse.Step(),
      "FillFineFullStep requires the half-step transfer and exactly two "
      "completed fine substeps.");
  // Only the box owning the valid source has the outgoing q in its outside
  // ghost. A generic ParallelCopy with source ghosts could choose an
  // unwritten duplicate from a neighboring FAB at a box corner.
  auto const fine_states = Access::State(m_fine).const_arrays();
  for (int q = 1; q < d3q19::ndir; ++q) {
    auto const& route = m_fine_outgoing_routes[q];
    if (!route.buffer) {
      continue;
    }
    DistributionFab& outgoing = *route.buffer;
    auto const destinations = outgoing.arrays();
    int const* source_local_index = route.source_local_index.data();
    int const direction = q;
    ParallelFor(outgoing, [=] AMREX_GPU_DEVICE(int local_box, int i, int j,
                                               int k) noexcept {
      auto const destination = destinations[local_box];
      auto const fine_state = fine_states[source_local_index[local_box]];
      destination(i, j, k, 0) = fine_state(i, j, k, direction);
    });
  }
  // All outgoing route kernels read only the completed fine distribution and
  // write separate direction buffers. Finish them before ParallelCopy reads
  // those buffers, then preserve the original direction order of the copies.
  Gpu::streamSynchronize();
  for (int q = 1; q < d3q19::ndir; ++q) {
    auto const& route = m_fine_outgoing_routes[q];
    if (!route.buffer) {
      continue;
    }
    DistributionFab& outgoing = *route.buffer;
    m_fine_transfer_stage.ParallelCopy(outgoing, 0, q, 1, 0, 0);
  }
  m_full_step_saved = true;

  auto const stencil = Access::StencilData(m_fine);
  Real const* weights = stencil.weights;
  int const* cx = stencil.cx;
  int const* cy = stencil.cy;
  int const* cz = stencil.cz;
  auto const opposite = stencil.opposite;
  bool const coarse_state_after_even_step = m_coarse_state_after_even_step;
  auto const coarse_states = m_coarse_shell.const_arrays();
  auto const coarse_valid_masks = m_coarse_valid_mask.const_arrays();
  auto const coarse_donor_masks = m_coarse_donor_mask.const_arrays();
  auto const coarse_gradient_masks = m_coarse_gradient_mask.const_arrays();
  auto const first_states = m_fine_first_step_snapshot.const_arrays();
  auto const fine_valid_masks = m_fine_valid_mask.const_arrays();
  for (int q = 1; q < d3q19::ndir; ++q) {
    auto const& route = m_fine_incoming_routes[q];
    if (!route.buffer) {
      continue;
    }
    DistributionFab& incoming = *route.buffer;
    auto const destinations = incoming.arrays();
    int const* source_local_index = route.source_local_index.data();
    int const direction = q;
    ParallelFor(incoming, [=] AMREX_GPU_DEVICE(int local_box, int i, int j,
                                               int k) noexcept {
      int const source_box = source_local_index[local_box];
      auto const destination = destinations[local_box];
      auto const coarse_state = coarse_states[source_box];
      auto const coarse_valid_mask = coarse_valid_masks[source_box];
      auto const coarse_donor_mask = coarse_donor_masks[source_box];
      auto const coarse_gradient_mask = coarse_gradient_masks[source_box];
      auto const first = first_states[source_box];
      auto const fine_valid_mask = fine_valid_masks[source_box];
      Box const coarse_mask_box(coarse_donor_mask);
      Box const fine_mask_box(fine_valid_mask);
      int const source_x = i - 2 * cx[direction];
      int const source_y = j - 2 * cy[direction];
      int const source_z = k - 2 * cz[direction];
      IntVect const initial_source(AMREX_D_DECL(source_x, source_y, source_z));
      if (fine_mask_box.contains(initial_source) &&
          fine_valid_mask(source_x, source_y, source_z) != 0) {
        // A fine population can cross a one-cell virtual gap and reenter
        // the fine region without a coarse donor or a virtual collision.
        destination(i, j, k, 0) =
            first(source_x, source_y, source_z, opposite[direction]);
        return;
      }
      Real const fine_population = ExplodeCoarseOutgoing(
          coarse_state, coarse_valid_mask, coarse_donor_mask,
          coarse_gradient_mask, coarse_mask_box, CoarseIndex(source_x),
          CoarseIndex(source_y), CoarseIndex(source_z), direction,
          ChildIndex(source_x), ChildIndex(source_y), ChildIndex(source_z),
          coarse_state_after_even_step, weights, cx, cy, cz, opposite);
      destination(i, j, k, 0) =
          EncodePopulation(fine_population, weights[direction]);
    });
  }
  // Incoming route kernels read only the coarse snapshot and first fine
  // snapshot; each writes its own direction buffer. Copy after all producers
  // finish so subsequent copies cannot affect any pending producer.
  Gpu::streamSynchronize();
  for (int q = 1; q < d3q19::ndir; ++q) {
    auto const& route = m_fine_incoming_routes[q];
    if (!route.buffer) {
      continue;
    }
    DistributionFab& incoming = *route.buffer;
    Access::State(m_fine).ParallelCopy(incoming, 0, q, 1, 0, 0);
  }
}

void CoarseFineBoundary::RestrictFineToCoarse() {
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
      [=] AMREX_GPU_DEVICE(int local_box, int i, int j, int k, int direction,
                           int shift_x, int shift_y,
                           int shift_z) noexcept -> Population {
    auto const coarse_state = coarse_states[local_box];
    auto const coarse_valid_mask = coarse_valid_masks[local_box];
    auto const coarse_donor_mask = coarse_donor_masks[local_box];
    auto const coarse_gradient_mask = coarse_gradient_masks[local_box];
    auto const first = first_states[local_box];
    auto const second = second_states[local_box];
    auto const fine_valid_mask = fine_valid_masks[local_box];
    Box const coarse_mask_box(coarse_donor_mask);
    Box const fine_mask_box(fine_valid_mask);
    int const target_x = i - shift_x;
    int const target_y = j - shift_y;
    int const target_z = k - shift_z;
    Real children[8];
    for (int child = 0; child < 8; ++child) {
      int const fine_x = 2 * target_x + (child & 1);
      int const fine_y = 2 * target_y + ((child >> 1) & 1);
      int const fine_z = 2 * target_z + ((child >> 2) & 1);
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
        children[child] =
            DecodePopulation(first(initial_source[0], initial_source[1],
                                   initial_source[2], opposite[direction]),
                             weights[direction]);
        continue;
      }
      int const source_x = CoarseIndex(initial_source[0]);
      int const source_y = CoarseIndex(initial_source[1]);
      int const source_z = CoarseIndex(initial_source[2]);
      children[child] = ExplodeCoarseOutgoing(
          coarse_state, coarse_valid_mask, coarse_donor_mask,
          coarse_gradient_mask, coarse_mask_box, source_x, source_y, source_z,
          direction, ChildIndex(initial_source[0]),
          ChildIndex(initial_source[1]), ChildIndex(initial_source[2]),
          coarse_state_after_even_step, weights, cx, cy, cz, opposite);
    }
    return EncodePopulation(volumetric::Coalesce(children), weights[direction]);
  };
  // Coalesce every physical direction once on its unshifted shell cell.
  // The eight-child reduction order for each q is unchanged by AA parity.
  auto const outputs = m_restrict_shell_values.arrays();
  ParallelFor(m_restrict_shell_values, [=] AMREX_GPU_DEVICE(int local_box,
                                                            int i, int j,
                                                            int k) noexcept {
    auto const output = outputs[local_box];
    for (int q = 0; q < d3q19::ndir; ++q) {
      output(i, j, k, q) = coalesce_population(local_box, i, j, k, q, 0, 0, 0);
    }
  });
  Gpu::streamSynchronize();
  if (!coarse_state_after_even_step) {
    Access::State(m_coarse).ParallelCopy(m_restrict_shell_values, 0, 0,
                                         d3q19::ndir, 0, 0);
  } else {
    // Gather the narrow shell once onto the actual parent owners, including
    // one ghost cell for the AA direction shift. Each valid parent slot is
    // then written by its owning rank.
    m_restrict_parent_values.ParallelCopy(m_restrict_shell_values, 0, 0,
                                          d3q19::ndir, 0, 1);
    auto const received = m_restrict_parent_values.const_arrays();
    auto const shell_masks = m_restrict_shell_mask.const_arrays();
    auto const coarse_fields = Access::State(m_coarse).arrays();
    int const* parent_local_index = m_restrict_parent_local_index.data();
    ParallelFor(
        m_restrict_parent_values,
        [=] AMREX_GPU_DEVICE(int local_box, int i, int j, int k) noexcept {
          auto const source = received[local_box];
          auto const shell_mask = shell_masks[local_box];
          auto const destination = coarse_fields[parent_local_index[local_box]];
          for (int q = 0; q < d3q19::ndir; ++q) {
            int const source_x = i + cx[q];
            int const source_y = j + cy[q];
            int const source_z = k + cz[q];
            if (shell_mask(source_x, source_y, source_z) != 0) {
              destination(i, j, k, opposite[q]) =
                  source(source_x, source_y, source_z, q);
            }
          }
        });
    Gpu::streamSynchronize();
    Access::RefreshHaloAfterEvenStep(m_coarse);
  }
}

} // namespace lbm3d
