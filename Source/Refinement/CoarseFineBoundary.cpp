#include "CoarseFineBoundary.H"
#include "VolumetricTransfer.H"

#include <Distribution.H>
#include <HaloExchange.H>

#include <AMReX_Gpu.H>
#include <AMReX_GpuLaunch.H>
#include <AMReX_MFIter.H>

using namespace amrex;

namespace lbm3d {

namespace {

AMREX_GPU_DEVICE AMREX_FORCE_INLINE int CoarseIndex(int fine_index) noexcept {
  return fine_index >= 0 ? fine_index / 2 : (fine_index - 1) / 2;
}

AMREX_GPU_DEVICE AMREX_FORCE_INLINE int ChildIndex(int fine_index) noexcept {
  return fine_index - 2 * CoarseIndex(fine_index);
}

// A completed odd AA step has just collided locally into opposite slots.
// A completed even step has just scattered each source's outgoing q to
// source+e_q. Both branches read the same post-collision physical population.
AMREX_GPU_DEVICE AMREX_FORCE_INLINE Real ReadCoarseOutgoing(
    Array4<Population const> const& coarse_state, int source_x, int source_y,
    int source_z, int q, bool completed_odd, Real const* weights, int const* cx,
    int const* cy, int const* cz,
    GpuArray<int, d3q19::ndir> const& opposite) noexcept {
  Population const stored =
      completed_odd ? coarse_state(source_x, source_y, source_z, opposite[q])
                    : coarse_state(source_x + cx[q], source_y + cy[q],
                                   source_z + cz[q], q);
  return DecodePopulation(stored, weights[q]);
}

AMREX_GPU_DEVICE AMREX_FORCE_INLINE Real CoarseGradient(
    Array4<Population const> const& coarse_state, Box const& parent_region,
    Box const& coarse_region, int source_x, int source_y, int source_z, int q,
    int axis, bool completed_odd, Real outgoing, Real const* weights,
    int const* cx, int const* cy, int const* cz,
    GpuArray<int, d3q19::ndir> const& opposite) noexcept {
  IntVect minus(AMREX_D_DECL(source_x, source_y, source_z));
  IntVect plus = minus;
  --minus[axis];
  ++plus[axis];
  IntVect minus_storage = minus;
  IntVect plus_storage = plus;
  if (!completed_odd) {
    IntVect const q_shift(AMREX_D_DECL(cx[q], cy[q], cz[q]));
    minus_storage += q_shift;
    plus_storage += q_shift;
  }
  int const coordinate = axis == 0 ? source_x : axis == 1 ? source_y : source_z;
  bool const has_minus = coordinate > coarse_region.smallEnd(axis) - 2 &&
                         !coarse_region.contains(minus) &&
                         parent_region.contains(minus) &&
                         parent_region.contains(minus_storage);
  bool const has_plus = coordinate < coarse_region.bigEnd(axis) + 2 &&
                        !coarse_region.contains(plus) &&
                        parent_region.contains(plus) &&
                        parent_region.contains(plus_storage);
  if (has_minus && has_plus) {
    Real const left =
        ReadCoarseOutgoing(coarse_state, minus[0], minus[1], minus[2], q,
                           completed_odd, weights, cx, cy, cz, opposite);
    Real const right =
        ReadCoarseOutgoing(coarse_state, plus[0], plus[1], plus[2], q,
                           completed_odd, weights, cx, cy, cz, opposite);
    return 0.5 * (right - left);
  }
  if (has_plus) {
    Real const right =
        ReadCoarseOutgoing(coarse_state, plus[0], plus[1], plus[2], q,
                           completed_odd, weights, cx, cy, cz, opposite);
    return right - outgoing;
  }
  if (has_minus) {
    Real const left =
        ReadCoarseOutgoing(coarse_state, minus[0], minus[1], minus[2], q,
                           completed_odd, weights, cx, cy, cz, opposite);
    return outgoing - left;
  }
  return 0.0;
}

AMREX_GPU_DEVICE AMREX_FORCE_INLINE Real ExplodeCoarseOutgoing(
    Array4<Population const> const& coarse_state, Box const& parent_region,
    Box const& coarse_region, int source_x, int source_y, int source_z, int q,
    int child_x, int child_y, int child_z, bool completed_odd,
    Real const* weights, int const* cx, int const* cy, int const* cz,
    GpuArray<int, d3q19::ndir> const& opposite) noexcept {
  Real const outgoing =
      ReadCoarseOutgoing(coarse_state, source_x, source_y, source_z, q,
                         completed_odd, weights, cx, cy, cz, opposite);
  Real gradient_x = CoarseGradient(
      coarse_state, parent_region, coarse_region, source_x, source_y, source_z,
      q, 0, completed_odd, outgoing, weights, cx, cy, cz, opposite);
  Real gradient_y = CoarseGradient(
      coarse_state, parent_region, coarse_region, source_x, source_y, source_z,
      q, 1, completed_odd, outgoing, weights, cx, cy, cz, opposite);
  Real gradient_z = CoarseGradient(
      coarse_state, parent_region, coarse_region, source_x, source_y, source_z,
      q, 2, completed_odd, outgoing, weights, cx, cy, cz, opposite);
  volumetric::LimitSlopesForPositiveChildren(outgoing, gradient_x, gradient_y,
                                             gradient_z);
  return volumetric::Explode(outgoing, gradient_x, gradient_y, gradient_z,
                             child_x, child_y, child_z);
}

} // namespace

CoarseFineBoundary::CoarseFineBoundary(LBM3D& coarse, LBM3D& fine,
                                       Box const& coarse_region)
    : m_coarse(coarse), m_fine(fine),
      m_parent_region(coarse.m_distribution.boxArray().minimalBox()),
      m_coarse_region(coarse_region),
      m_fine_region(amrex::refine(coarse_region, 2)) {
  AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
      coarse.m_initialized && fine.m_initialized &&
          fine.m_distribution.boxArray().minimalBox() == m_fine_region &&
          fine.m_distribution.boxArray().numPts() == m_fine_region.numPts() &&
          coarse.m_distribution.boxArray().numPts() ==
              m_parent_region.numPts() &&
          m_parent_region.contains(amrex::grow(coarse_region, 2)) &&
          fine.m_dt * 2.0 == coarse.m_dt && !coarse.m_has_body_force &&
          !fine.m_has_body_force,
      "CoarseFineBoundary requires initialized, unforced, aligned 2:1 AA "
      "levels and a two-cell parent margin.");

  BoxList patch;
  patch.push_back(coarse_region);
  BoxList shell;
  shell.complementIn(amrex::grow(coarse_region, 1), patch);
  BoxArray shell_boxes(shell);
  m_shell_mapping = DistributionMapping(shell_boxes);
  m_coarse_shell.define(shell_boxes, m_shell_mapping, d3q19::ndir, 2);
  m_restrict_even_buffers.resize(d3q19::ndir);
  m_restrict_odd_buffers.resize(d3q19::ndir);
  for (int q = 0; q < d3q19::ndir; ++q) {
    m_restrict_even_buffers[q] =
        std::make_unique<DistributionFab>(shell_boxes, m_shell_mapping, 1, 0);
    if (q != 0) {
      BoxArray shifted_boxes = shell_boxes;
      shifted_boxes.shift(
          IntVect(AMREX_D_DECL(-d3q19::cx[q], -d3q19::cy[q], -d3q19::cz[q])));
      m_restrict_odd_buffers[q] = std::make_unique<DistributionFab>(
          shifted_boxes, m_shell_mapping, 1, 0);
    }
  }
  shell_boxes.refine(2);
  m_fine_first.define(shell_boxes, m_shell_mapping, d3q19::ndir, 2);
  m_fine_second.define(shell_boxes, m_shell_mapping, d3q19::ndir, 0);

  auto const& boxes = fine.m_distribution.boxArray();
  BoxList fine_coverage;
  fine_coverage.push_back(m_fine_region);
  m_fine_outgoing_routes.resize(d3q19::ndir);
  m_fine_incoming_routes.resize(d3q19::ndir);
  for (int q = 1; q < d3q19::ndir; ++q) {
    BoxList route_boxes;
    Vector<int> owners;
    auto& route = m_fine_outgoing_routes[q];
    IntVect const shift(AMREX_D_DECL(d3q19::cx[q], d3q19::cy[q], d3q19::cz[q]));
    for (int index = 0; index < boxes.size(); ++index) {
      Box shifted = boxes[index];
      shifted.shift(shift);
      BoxList outside;
      outside.complementIn(shifted, fine_coverage);
      for (Box const& segment : outside) {
        route_boxes.push_back(segment);
        owners.push_back(fine.m_distribution.DistributionMap()[index]);
        route.source_box_index.push_back(index);
      }
    }
    if (!route.source_box_index.empty()) {
      route.boxes = BoxArray(route_boxes);
      route.mapping = DistributionMapping(owners);
      route.buffer =
          std::make_unique<DistributionFab>(route.boxes, route.mapping, 1, 0);
    }

    BoxList incoming_boxes;
    Vector<int> incoming_owners;
    auto& incoming_route = m_fine_incoming_routes[q];
    for (int index = 0; index < shell_boxes.size(); ++index) {
      Box shifted = shell_boxes[index];
      shifted.shift(shift);
      Box const target = shifted & m_fine_region;
      if (target.ok()) {
        incoming_boxes.push_back(target);
        incoming_owners.push_back(m_shell_mapping[index]);
        incoming_route.source_box_index.push_back(index);
      }
    }
    if (!incoming_route.source_box_index.empty()) {
      incoming_route.boxes = BoxArray(incoming_boxes);
      incoming_route.mapping = DistributionMapping(incoming_owners);
      incoming_route.buffer = std::make_unique<DistributionFab>(
          incoming_route.boxes, incoming_route.mapping, 1, 0);
    }
  }
}

void CoarseFineBoundary::SaveCoarseOld() {
  AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
      m_fine.Step() == 2 * m_coarse.Step(),
      "Coarse and fine AA levels must start each coarse step synchronized.");
  m_coarse_step_before = m_coarse.Step();
  m_half_step_saved = false;
  m_full_step_saved = false;
}

void CoarseFineBoundary::SaveCoarseNew() {
  AMREX_ALWAYS_ASSERT(m_coarse.Step() == m_coarse_step_before + 1);
  m_coarse_completed_odd = (m_coarse.Step() % 2) != 0;
  m_coarse_shell.ParallelCopy(m_coarse.m_distribution, 0, 0, d3q19::ndir, 0, 2);
}

void CoarseFineBoundary::FillFineHalfStep() {
  AMREX_ALWAYS_ASSERT(m_coarse.Step() == m_coarse_step_before + 1 &&
                      m_fine.Step() % 2 == 1);
  // After an even AA step, source opposite[q] is the first fine
  // post-collision outgoing q. Preserve only the one-coarse-cell shell.
  m_fine_first.ParallelCopy(m_fine.m_distribution, 0, 0, d3q19::ndir, 0, 2);
  m_half_step_saved = true;

  Real const* weights = m_fine.m_weights_device.data();
  int const* cx = m_fine.m_cx_device.data();
  int const* cy = m_fine.m_cy_device.data();
  int const* cz = m_fine.m_cz_device.data();
  auto const opposite = m_fine.m_opposite;
  bool const completed_odd = m_coarse_completed_odd;
  Box const parent_region = m_parent_region;
  Box const coarse_region = m_coarse_region;
  Box const fine_region = m_fine_region;
  // This shell doubles as temporary incoming storage until the second fine
  // step. Copy from its valid cells into the fine patch's exterior ghost.
  for (MFIter mfi(m_fine_second, false); mfi.isValid(); ++mfi) {
    auto const incoming = m_fine_second.array(mfi);
    auto const coarse_state = m_coarse_shell.const_array(mfi);
    Box const box = mfi.validbox();
    ParallelFor(box, [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept {
      int const source_x = CoarseIndex(i);
      int const source_y = CoarseIndex(j);
      int const source_z = CoarseIndex(k);
      for (int q = 0; q < d3q19::ndir; ++q) {
        IntVect const target(AMREX_D_DECL(i + cx[q], j + cy[q], k + cz[q]));
        if (!fine_region.contains(target)) {
          incoming(i, j, k, opposite[q]) = Population(0);
          continue;
        }
        Real const fine_population = ExplodeCoarseOutgoing(
            coarse_state, parent_region, coarse_region, source_x, source_y,
            source_z, q, ChildIndex(i), ChildIndex(j), ChildIndex(k),
            completed_odd, weights, cx, cy, cz, opposite);
        incoming(i, j, k, opposite[q]) =
            EncodePopulation(fine_population, weights[q]);
      }
    });
  }
  Gpu::streamSynchronize();
  m_fine.m_distribution.ParallelCopy(m_fine_second, 0, 0, d3q19::ndir, 0, 1);
}

void CoarseFineBoundary::FillFineFullStep() {
  AMREX_ALWAYS_ASSERT(m_half_step_saved && m_fine.Step() % 2 == 0);
  // Only the box owning the valid source has the outgoing q in its outside
  // ghost. A generic ParallelCopy with source ghosts could choose an
  // unwritten duplicate from a neighboring FAB at a box corner.
  for (int q = 1; q < d3q19::ndir; ++q) {
    auto const& route = m_fine_outgoing_routes[q];
    if (route.source_box_index.empty()) {
      continue;
    }
    DistributionFab& outgoing = *route.buffer;
    for (MFIter mfi(outgoing, false); mfi.isValid(); ++mfi) {
      auto const destination = outgoing.array(mfi);
      auto const fine_state = m_fine.m_distribution.const_array(
          route.source_box_index[mfi.index()]);
      Box const box = mfi.validbox();
      int const direction = q;
      ParallelFor(box, [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept {
        destination(i, j, k, 0) = fine_state(i, j, k, direction);
      });
    }
    Gpu::streamSynchronize();
    m_fine_second.ParallelCopy(outgoing, 0, q, 1, 0, 0);
  }
  m_full_step_saved = true;

  Real const* weights = m_fine.m_weights_device.data();
  int const* cx = m_fine.m_cx_device.data();
  int const* cy = m_fine.m_cy_device.data();
  int const* cz = m_fine.m_cz_device.data();
  auto const opposite = m_fine.m_opposite;
  bool const completed_odd = m_coarse_completed_odd;
  Box const parent_region = m_parent_region;
  Box const coarse_region = m_coarse_region;
  for (int q = 1; q < d3q19::ndir; ++q) {
    auto const& route = m_fine_incoming_routes[q];
    if (route.source_box_index.empty()) {
      continue;
    }
    DistributionFab& incoming = *route.buffer;
    for (MFIter mfi(incoming, false); mfi.isValid(); ++mfi) {
      auto const destination = incoming.array(mfi);
      auto const coarse_state =
          m_coarse_shell.const_array(route.source_box_index[mfi.index()]);
      Box const box = mfi.validbox();
      int const direction = q;
      ParallelFor(box, [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept {
        int const source_x = i - 2 * cx[direction];
        int const source_y = j - 2 * cy[direction];
        int const source_z = k - 2 * cz[direction];
        Real const fine_population = ExplodeCoarseOutgoing(
            coarse_state, parent_region, coarse_region, CoarseIndex(source_x),
            CoarseIndex(source_y), CoarseIndex(source_z), direction,
            ChildIndex(source_x), ChildIndex(source_y), ChildIndex(source_z),
            completed_odd, weights, cx, cy, cz, opposite);
        destination(i, j, k, 0) =
            EncodePopulation(fine_population, weights[direction]);
      });
    }
    Gpu::streamSynchronize();
    m_fine.m_distribution.ParallelCopy(incoming, 0, q, 1, 0, 0);
  }
}

void CoarseFineBoundary::RestrictFineToCoarse() {
  AMREX_ALWAYS_ASSERT(m_half_step_saved && m_full_step_saved &&
                      m_fine.Step() == 2 * m_coarse.Step());
  bool const completed_odd = m_coarse_completed_odd;
  Real const* weights = m_fine.m_weights_device.data();
  int const* cx = m_fine.m_cx_device.data();
  int const* cy = m_fine.m_cy_device.data();
  int const* cz = m_fine.m_cz_device.data();
  auto const opposite = m_fine.m_opposite;
  Box const parent_region = m_parent_region;
  Box const coarse_region = m_coarse_region;
  Box const fine_region = m_fine_region;
  for (int q = 0; q < d3q19::ndir; ++q) {
    IntVect shift(0);
    if (completed_odd) {
      shift =
          IntVect(AMREX_D_DECL(-d3q19::cx[q], -d3q19::cy[q], -d3q19::cz[q]));
    }
    DistributionFab& source = completed_odd && q != 0
                                  ? *m_restrict_odd_buffers[q]
                                  : *m_restrict_even_buffers[q];
    for (MFIter mfi(source, false); mfi.isValid(); ++mfi) {
      auto const output = source.array(mfi);
      auto const coarse_state = m_coarse_shell.const_array(mfi);
      auto const first = m_fine_first.const_array(mfi);
      auto const second = m_fine_second.const_array(mfi);
      int const direction = q;
      Box const box = mfi.validbox();
      ParallelFor(box, [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept {
        int const target_x = i - shift[0];
        int const target_y = j - shift[1];
        int const target_z = k - shift[2];
        Real children[8];
        for (int child = 0; child < 8; ++child) {
          int const fine_x = 2 * target_x + (child & 1);
          int const fine_y = 2 * target_y + ((child >> 1) & 1);
          int const fine_z = 2 * target_z + ((child >> 2) & 1);
          IntVect const half_source(AMREX_D_DECL(fine_x - cx[direction],
                                                 fine_y - cy[direction],
                                                 fine_z - cz[direction]));
          if (fine_region.contains(half_source)) {
            children[child] = DecodePopulation(
                second(fine_x, fine_y, fine_z, direction), weights[direction]);
            continue;
          }
          IntVect const initial_source(AMREX_D_DECL(
              fine_x - 2 * cx[direction], fine_y - 2 * cy[direction],
              fine_z - 2 * cz[direction]));
          if (fine_region.contains(initial_source)) {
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
              coarse_state, parent_region, coarse_region, source_x, source_y,
              source_z, direction, ChildIndex(initial_source[0]),
              ChildIndex(initial_source[1]), ChildIndex(initial_source[2]),
              completed_odd, weights, cx, cy, cz, opposite);
        }
        output(i, j, k, 0) = EncodePopulation(volumetric::Coalesce(children),
                                              weights[direction]);
      });
    }
    Gpu::streamSynchronize();
    int const coarse_component = completed_odd ? m_coarse.m_opposite[q] : q;
    m_coarse.m_distribution.ParallelCopy(source, 0, coarse_component, 1, 0, 0);
  }
  if (completed_odd) {
    m_coarse.m_halo_exchange->BeginFill();
    m_coarse.m_halo_exchange->Finish();
  }
}

} // namespace lbm3d
