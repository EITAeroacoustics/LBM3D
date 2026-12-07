#include "CoarseFineBoundary.H"
#include "VolumetricTransfer.H"

#include <Distribution.H>
#include <LBM3D.H>

#include <AMReX_BoxList.H>
#include <AMReX_Gpu.H>
#include <AMReX_GpuLaunch.H>
#include <AMReX_MFIter.H>
#include <AMReX_ParallelDescriptor.H>

#include <algorithm>
#include <utility>
#include <vector>

using namespace amrex;

namespace lbm3d {

namespace {

bool Covers(BoxArray const& covering, BoxArray const& required) {
  BoxList uncovered;
  for (int index = 0; index < required.size(); ++index) {
    covering.complementIn(uncovered, required[index]);
    if (!uncovered.isEmpty()) {
      return false;
    }
  }
  return true;
}

// Build a device mask once from the case's BoxArrays. Each mask FAB is local
// to an interface segment, so separated refined regions do not allocate a
// dense mask over their bounding box.
void FillCoverageMask(iMultiFab& mask, BoxArray const& included,
                      BoxArray const* excluded = nullptr) {
  for (MFIter mfi(mask, false); mfi.isValid(); ++mfi) {
    auto& fab = mask[mfi];
    Box const box = fab.box();
    std::vector<int> host(static_cast<std::size_t>(box.numPts()), 0);
    int const lo_x = box.smallEnd(0);
    int const lo_y = box.smallEnd(1);
    int const lo_z = box.smallEnd(2);
    int const nx = box.length(0);
    int const ny = box.length(1);
    auto paint = [&](BoxArray const& regions, int value) {
      for (auto const& intersection : regions.intersections(box)) {
        Box const& overlap = intersection.second;
        for (int k = overlap.smallEnd(2); k <= overlap.bigEnd(2); ++k) {
          for (int j = overlap.smallEnd(1); j <= overlap.bigEnd(1); ++j) {
            for (int i = overlap.smallEnd(0); i <= overlap.bigEnd(0); ++i) {
              auto const offset =
                  static_cast<std::size_t>(i - lo_x) +
                  static_cast<std::size_t>(nx) * ((j - lo_y) + ny * (k - lo_z));
              host[offset] = value;
            }
          }
        }
      }
    };
    paint(included, 1);
    if (excluded != nullptr) {
      paint(*excluded, 0);
    }
    Gpu::copy(Gpu::hostToDevice, host.begin(), host.end(), fab.dataPtr());
  }
}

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

AMREX_GPU_DEVICE AMREX_FORCE_INLINE Real
CoarseGradient(Array4<Population const> const& coarse_state,
               Array4<int const> const& coarse_valid_mask,
               Array4<int const> const& coarse_donor_mask,
               Array4<int const> const& coarse_gradient_mask,
               Box const& mask_box, int source_x, int source_y, int source_z,
               int q, int axis, bool completed_odd, Real outgoing,
               Real const* weights, int const* cx, int const* cy, int const* cz,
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
    Array4<Population const> const& coarse_state,
    Array4<int const> const& coarse_valid_mask,
    Array4<int const> const& coarse_donor_mask,
    Array4<int const> const& coarse_gradient_mask, Box const& mask_box,
    int source_x, int source_y, int source_z, int q, int child_x, int child_y,
    int child_z, bool completed_odd, Real const* weights, int const* cx,
    int const* cy, int const* cz,
    GpuArray<int, d3q19::ndir> const& opposite) noexcept {
  Real const outgoing =
      ReadCoarseOutgoing(coarse_state, source_x, source_y, source_z, q,
                         completed_odd, weights, cx, cy, cz, opposite);
  Real gradient_x = CoarseGradient(
      coarse_state, coarse_valid_mask, coarse_donor_mask, coarse_gradient_mask,
      mask_box, source_x, source_y, source_z, q, 0, completed_odd, outgoing,
      weights, cx, cy, cz, opposite);
  Real gradient_y = CoarseGradient(
      coarse_state, coarse_valid_mask, coarse_donor_mask, coarse_gradient_mask,
      mask_box, source_x, source_y, source_z, q, 1, completed_odd, outgoing,
      weights, cx, cy, cz, opposite);
  Real gradient_z = CoarseGradient(
      coarse_state, coarse_valid_mask, coarse_donor_mask, coarse_gradient_mask,
      mask_box, source_x, source_y, source_z, q, 2, completed_odd, outgoing,
      weights, cx, cy, cz, opposite);
  volumetric::LimitSlopesForPositiveChildren(outgoing, gradient_x, gradient_y,
                                             gradient_z);
  return volumetric::Explode(outgoing, gradient_x, gradient_y, gradient_z,
                             child_x, child_y, child_z);
}

} // namespace

CoarseFineBoundary::CoarseFineBoundary(LBM3D& coarse, LBM3D& fine,
                                       BoxArray const& coarse_covered)
    : m_coarse(coarse), m_fine(fine) {
  auto const& parent_boxes = coarse.m_distribution.boxArray();
  auto const& fine_boxes = fine.m_distribution.boxArray();
  AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
      coarse.m_initialized && fine.m_initialized &&
          coarse_covered.numPts() * 8 == fine_boxes.numPts() &&
          fine.m_dt * 2.0 == coarse.m_dt && !coarse.m_has_body_force &&
          !fine.m_has_body_force,
      "CoarseFineBoundary requires initialized, unforced, aligned 2:1 AA "
      "levels with complete eight-cell fine children.");
  // Different BoxArray tilings may describe the same refined coverage.
  BoxArray expected_fine_coverage = coarse_covered;
  expected_fine_coverage.refine(2);
  AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
      Covers(expected_fine_coverage, fine_boxes) &&
          Covers(fine_boxes, expected_fine_coverage),
      "Fine boxes must cover exactly the 2:1 refinement of the coarse "
      "covered cells.");

  for (int index = 0; index < coarse_covered.size(); ++index) {
    BoxList outside_parent;
    outside_parent.complementIn(amrex::grow(coarse_covered[index], 2),
                                parent_boxes);
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
        outside_parent.isEmpty(),
        "Fine coverage requires two valid parent cells on every coarse-fine "
        "side.");
  }
  // Build a disjoint, one-parent-cell shell around every covered component.
  // It includes internal interfaces around coarse islands inside fine shells.
  BoxList shell;
  for (int index = 0; index < coarse_covered.size(); ++index) {
    BoxList outside;
    outside.complementIn(amrex::grow(coarse_covered[index], 1), coarse_covered);
    for (Box const& segment : outside) {
      BoxList unique;
      unique.complementIn(segment, shell);
      for (Box const& box : unique) {
        shell.push_back(box);
      }
    }
  }
  BoxArray shell_boxes(shell);
  // Keep the shell near the ranks supplying its two 19-component snapshots.
  DistributionMapping const default_mapping(shell_boxes);
  Vector<int> shell_owners = default_mapping.ProcessorMap();
  auto const& coarse_mapping = coarse.m_distribution.DistributionMap();
  auto const& fine_mapping = fine.m_distribution.DistributionMap();
  int const rank_count = ParallelDescriptor::NProcs();
  std::vector<Long> source_cells(rank_count);
  std::vector<int> source_ranks;
  for (int index = 0; index < shell_boxes.size(); ++index) {
    source_ranks.clear();
    auto count_source = [&](int rank, Long cells) {
      if (source_cells[rank] == 0) {
        source_ranks.push_back(rank);
      }
      source_cells[rank] += cells;
    };
    Box const coarse_needed = amrex::grow(shell_boxes[index], 2);
    for (auto const& intersection : parent_boxes.intersections(coarse_needed)) {
      count_source(coarse_mapping[intersection.first],
                   intersection.second.numPts());
    }
    Box const fine_needed =
        amrex::grow(amrex::refine(shell_boxes[index], 2), 2);
    for (auto const& intersection : fine_boxes.intersections(fine_needed)) {
      count_source(fine_mapping[intersection.first],
                   intersection.second.numPts());
    }
    std::sort(source_ranks.begin(), source_ranks.end());
    int owner = shell_owners[index];
    for (int rank : source_ranks) {
      if (source_cells[rank] > source_cells[owner]) {
        owner = rank;
      }
    }
    shell_owners[index] = owner;
    for (int rank : source_ranks) {
      source_cells[rank] = 0;
    }
  }
  m_shell_mapping = DistributionMapping(std::move(shell_owners));
  m_coarse_shell.define(shell_boxes, m_shell_mapping, d3q19::ndir, 2);
  m_coarse_valid_mask.define(shell_boxes, m_shell_mapping, 1, 2);
  FillCoverageMask(m_coarse_valid_mask, parent_boxes);
  m_coarse_donor_mask.define(shell_boxes, m_shell_mapping, 1, 2);
  FillCoverageMask(m_coarse_donor_mask, parent_boxes, &coarse_covered);
  // The gradient stencil may extend one cell beyond any shell segment. Use
  // the union here so changing how the same interface is tiled cannot alter
  // which donor neighbors contribute to a reconstructed population.
  BoxList gradient_regions;
  for (int index = 0; index < shell_boxes.size(); ++index) {
    gradient_regions.push_back(amrex::grow(shell_boxes[index], 1));
  }
  m_coarse_gradient_mask.define(shell_boxes, m_shell_mapping, 1, 2);
  FillCoverageMask(m_coarse_gradient_mask, BoxArray(gradient_regions));
  m_restrict_shell_values.define(shell_boxes, m_shell_mapping, d3q19::ndir, 0);
  BoxList restrict_boxes;
  Vector<int> restrict_owners;
  std::vector<int> restrict_parent_boxes;
  BoxArray grown_shell_boxes = shell_boxes;
  grown_shell_boxes.grow(1);
  for (int parent = 0; parent < parent_boxes.size(); ++parent) {
    BoxList candidates;
    auto intersections = grown_shell_boxes.intersections(parent_boxes[parent]);
    std::sort(intersections.begin(), intersections.end(),
              [](auto const& left, auto const& right) {
                return left.first < right.first;
              });
    for (auto const& intersection : intersections) {
      candidates.push_back(intersection.second);
    }
    for (Box const& region : removeOverlap(candidates)) {
      restrict_boxes.push_back(region);
      restrict_owners.push_back(coarse_mapping[parent]);
      restrict_parent_boxes.push_back(parent);
    }
  }
  m_restrict_parent_values.define(BoxArray(restrict_boxes),
                                  DistributionMapping(restrict_owners),
                                  d3q19::ndir, 1);
  m_restrict_shell_mask.define(m_restrict_parent_values.boxArray(),
                               m_restrict_parent_values.DistributionMap(), 1,
                               1);
  FillCoverageMask(m_restrict_shell_mask, shell_boxes);
  std::vector<int> local_parent_indices;
  for (int route_box : m_restrict_parent_values.IndexArray()) {
    int const parent = restrict_parent_boxes[route_box];
    int const local_parent = coarse.m_distribution.localindex(parent);
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
        local_parent >= 0,
        "Coarse-fine restriction route must have a local parent box owner.");
    local_parent_indices.push_back(local_parent);
  }
  m_restrict_parent_local_index.resize(local_parent_indices.size());
  if (!local_parent_indices.empty()) {
    Gpu::copy(Gpu::hostToDevice, local_parent_indices.begin(),
              local_parent_indices.end(),
              m_restrict_parent_local_index.begin());
  }
  shell_boxes.refine(2);
  m_fine_first.define(shell_boxes, m_shell_mapping, d3q19::ndir, 2);
  m_fine_second.define(shell_boxes, m_shell_mapping, d3q19::ndir, 0);
  m_fine_valid_mask.define(shell_boxes, m_shell_mapping, 1, 2);
  FillCoverageMask(m_fine_valid_mask, fine_boxes);

  // The route buffer and its source FAB have the same owner rank. Convert
  // global BoxArray indices to this rank's const_arrays() indices once.
  auto bind_route_source = [](DirectionalRoute& route,
                              DistributionFab const& source) {
    std::vector<int> local_indices;
    local_indices.reserve(route.buffer->local_size());
    for (int route_box_index : route.buffer->IndexArray()) {
      int const source_box_index = route.source_box_index[route_box_index];
      int const local_index = source.localindex(source_box_index);
      AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
          local_index >= 0,
          "Coarse-fine route buffer and source must have the same owner rank.");
      local_indices.push_back(local_index);
    }
    route.source_local_index.resize(local_indices.size());
    if (!local_indices.empty()) {
      Gpu::copy(Gpu::hostToDevice, local_indices.begin(), local_indices.end(),
                route.source_local_index.begin());
    }
  };

  m_fine_outgoing_routes.resize(d3q19::ndir);
  m_fine_incoming_routes.resize(d3q19::ndir);
  for (int q = 1; q < d3q19::ndir; ++q) {
    BoxList route_boxes;
    Vector<int> owners;
    auto& route = m_fine_outgoing_routes[q];
    IntVect const shift(AMREX_D_DECL(d3q19::cx[q], d3q19::cy[q], d3q19::cz[q]));
    for (int index = 0; index < fine_boxes.size(); ++index) {
      Box shifted = fine_boxes[index];
      shifted.shift(shift);
      BoxList outside;
      outside.complementIn(shifted, fine_boxes);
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
      bind_route_source(route, fine.m_distribution);
    }

    BoxList incoming_boxes;
    Vector<int> incoming_owners;
    auto& incoming_route = m_fine_incoming_routes[q];
    for (int index = 0; index < shell_boxes.size(); ++index) {
      Box shifted = shell_boxes[index];
      shifted.shift(shift);
      auto intersections = fine_boxes.intersections(shifted);
      std::sort(intersections.begin(), intersections.end(),
                [](auto const& left, auto const& right) {
                  return left.first < right.first;
                });
      for (auto const& intersection : intersections) {
        incoming_boxes.push_back(intersection.second);
        incoming_owners.push_back(m_shell_mapping[index]);
        incoming_route.source_box_index.push_back(index);
      }
    }
    if (!incoming_route.source_box_index.empty()) {
      incoming_route.boxes = BoxArray(incoming_boxes);
      incoming_route.mapping = DistributionMapping(incoming_owners);
      incoming_route.buffer = std::make_unique<DistributionFab>(
          incoming_route.boxes, incoming_route.mapping, 1, 0);
      bind_route_source(incoming_route, m_coarse_shell);
    }
  }
}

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
  m_coarse_completed_odd = (m_coarse.Step() % 2) != 0;
  m_coarse_shell.ParallelCopy(m_coarse.m_distribution, 0, 0, d3q19::ndir, 0, 2);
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
  m_fine_first.ParallelCopy(m_fine.m_distribution, 0, 0, d3q19::ndir, 0, 2);
  m_half_step_saved = true;

  Real const* weights = m_fine.m_weights_device.data();
  int const* cx = m_fine.m_cx_device.data();
  int const* cy = m_fine.m_cy_device.data();
  int const* cz = m_fine.m_cz_device.data();
  auto const opposite = m_fine.m_opposite;
  bool const completed_odd = m_coarse_completed_odd;
  // This shell doubles as temporary incoming storage until the second fine
  // step. Copy from its valid cells into the fine patch's exterior ghost.
  auto const incoming_arrays = m_fine_second.arrays();
  auto const coarse_states = m_coarse_shell.const_arrays();
  auto const coarse_valid_masks = m_coarse_valid_mask.const_arrays();
  auto const coarse_donor_masks = m_coarse_donor_mask.const_arrays();
  auto const coarse_gradient_masks = m_coarse_gradient_mask.const_arrays();
  auto const fine_valid_masks = m_fine_valid_mask.const_arrays();
  ParallelFor(m_fine_second, [=] AMREX_GPU_DEVICE(int local_box, int i, int j,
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
          q, ChildIndex(i), ChildIndex(j), ChildIndex(k), completed_odd,
          weights, cx, cy, cz, opposite);
      incoming(i, j, k, opposite[q]) =
          EncodePopulation(fine_population, weights[q]);
    }
  });
  Gpu::streamSynchronize();
  m_fine.m_distribution.ParallelCopy(m_fine_second, 0, 0, d3q19::ndir, 0, 1);
}

void CoarseFineBoundary::FillFineFullStep() {
  AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
      m_half_step_saved && m_fine.Step() == 2 * m_coarse.Step(),
      "FillFineFullStep requires the half-step transfer and exactly two "
      "completed fine substeps.");
  // Only the box owning the valid source has the outgoing q in its outside
  // ghost. A generic ParallelCopy with source ghosts could choose an
  // unwritten duplicate from a neighboring FAB at a box corner.
  auto const fine_states = m_fine.m_distribution.const_arrays();
  for (int q = 1; q < d3q19::ndir; ++q) {
    auto const& route = m_fine_outgoing_routes[q];
    if (route.source_box_index.empty()) {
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
    if (route.source_box_index.empty()) {
      continue;
    }
    DistributionFab& outgoing = *route.buffer;
    m_fine_second.ParallelCopy(outgoing, 0, q, 1, 0, 0);
  }
  m_full_step_saved = true;

  Real const* weights = m_fine.m_weights_device.data();
  int const* cx = m_fine.m_cx_device.data();
  int const* cy = m_fine.m_cy_device.data();
  int const* cz = m_fine.m_cz_device.data();
  auto const opposite = m_fine.m_opposite;
  bool const completed_odd = m_coarse_completed_odd;
  auto const coarse_states = m_coarse_shell.const_arrays();
  auto const coarse_valid_masks = m_coarse_valid_mask.const_arrays();
  auto const coarse_donor_masks = m_coarse_donor_mask.const_arrays();
  auto const coarse_gradient_masks = m_coarse_gradient_mask.const_arrays();
  auto const first_states = m_fine_first.const_arrays();
  auto const fine_valid_masks = m_fine_valid_mask.const_arrays();
  for (int q = 1; q < d3q19::ndir; ++q) {
    auto const& route = m_fine_incoming_routes[q];
    if (route.source_box_index.empty()) {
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
          completed_odd, weights, cx, cy, cz, opposite);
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
    if (route.source_box_index.empty()) {
      continue;
    }
    DistributionFab& incoming = *route.buffer;
    m_fine.m_distribution.ParallelCopy(incoming, 0, q, 1, 0, 0);
  }
}

void CoarseFineBoundary::RestrictFineToCoarse() {
  AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
      m_half_step_saved && m_full_step_saved &&
          m_fine.Step() == 2 * m_coarse.Step(),
      "RestrictFineToCoarse requires both fine transfers at the matching "
      "coarse and fine time.");
  bool const completed_odd = m_coarse_completed_odd;
  Real const* weights = m_fine.m_weights_device.data();
  int const* cx = m_fine.m_cx_device.data();
  int const* cy = m_fine.m_cy_device.data();
  int const* cz = m_fine.m_cz_device.data();
  auto const opposite = m_fine.m_opposite;
  auto const coarse_states = m_coarse_shell.const_arrays();
  auto const coarse_valid_masks = m_coarse_valid_mask.const_arrays();
  auto const coarse_donor_masks = m_coarse_donor_mask.const_arrays();
  auto const coarse_gradient_masks = m_coarse_gradient_mask.const_arrays();
  auto const first_states = m_fine_first.const_arrays();
  auto const second_states = m_fine_second.const_arrays();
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
          completed_odd, weights, cx, cy, cz, opposite);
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
  if (!completed_odd) {
    m_coarse.m_distribution.ParallelCopy(m_restrict_shell_values, 0, 0,
                                         d3q19::ndir, 0, 0);
  } else {
    // Gather the narrow shell once onto the actual parent owners, including
    // one ghost cell for the AA direction shift. Each valid parent slot is
    // then written by its owning rank.
    m_restrict_parent_values.ParallelCopy(m_restrict_shell_values, 0, 0,
                                          d3q19::ndir, 0, 1);
    auto const received = m_restrict_parent_values.const_arrays();
    auto const shell_masks = m_restrict_shell_mask.const_arrays();
    auto const coarse_fields = m_coarse.m_distribution.arrays();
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
    m_coarse.FillCurrentHalo();
  }
}

} // namespace lbm3d
