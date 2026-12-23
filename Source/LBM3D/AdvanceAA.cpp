#include <RelaxationPolicy.H>
#include <AMReX_BLProfiler.H>
#include "LBM3D.H"
#include <MpiProfile.H>
#include "AAWorkPlan.H"
#include "Collision.H"
#include "HaloExchange.H"
#include "PopulationStepCorrection.H"

#include <AMReX_Gpu.H>
#include <AMReX_GpuDevice.H>
#include <AMReX_GpuLaunch.H>
#include <AMReX_MFIter.H>
#include <AMReX_MFParallelFor.H>

#include <D3Q19.H>
#include <array>
#include <type_traits>

using namespace amrex;

namespace lbm3d {

namespace {

template <bool Even, bool Forced, bool Sponge, typename Relaxation>
AMREX_GPU_DEVICE AMREX_FORCE_INLINE void
AdvanceCell(amrex::Array4<Population> const& state, int i, int j, int k,
            Relaxation relaxation,
            amrex::GpuArray<Real, 3> const& force_impulse,
            EquilibriumSponge const& sponge, Real strength) noexcept {
  if constexpr (Sponge) {
    if (strength == 0.0) {
      // Match the regular collision arithmetic on zero-valued patches.
      AdvanceCell<Even, Forced, false>(state, i, j, k, relaxation,
                                       force_impulse, sponge, 0.0);
      return;
    }
  }
  // Local constexpr copies expose the fixed stencil to the device compiler.
  // The unrolled loops then need no runtime direction products or table loads.
  constexpr auto cx = d3q19::cx;
  constexpr auto cy = d3q19::cy;
  constexpr auto cz = d3q19::cz;
  constexpr auto opposite = d3q19::opposite;
  constexpr auto weights = [] {
    std::array<Real, d3q19::ndir> result{};
    for (int q = 0; q < d3q19::ndir; ++q)
      result[q] = Real(d3q19::weight_numerators[q]) / d3q19::weight_denominator;
    return result;
  }();
  Real incoming[d3q19::ndir];
  for (int q = 0; q < d3q19::ndir; ++q) {
    if constexpr (Even) {
      incoming[q] = DecodePopulation(state(i, j, k, q), weights[q]);
    } else {
      int const sx = cx[q];
      int const sy = cy[q];
      int const sz = cz[q];
      incoming[q] = DecodePopulation(state(i - sx, j - sy, k - sz, opposite[q]),
                                     weights[q]);
    }
  }

  CellCollision<Forced, Sponge> const collision(
      incoming, cx.data(), cy.data(), cz.data(), relaxation, force_impulse,
      sponge, strength);
  // All 19 reads finish before any write. Even reversal permutes local slots;
  // odd target A[q, x+c_q] was read by this cell as incoming[opposite[q]].
  // Each cell therefore writes exactly its own read-address set.
  for (int q = 0; q < d3q19::ndir; ++q) {
    Real const post_collision = collision.PopulationAfterCollision(
        incoming[q], weights[q], cx[q], cy[q], cz[q], q);
    Population const outgoing = EncodePopulation(post_collision, weights[q]);
    if constexpr (Even) {
      state(i, j, k, opposite[q]) = outgoing;
    } else {
      int const sx = cx[q];
      int const sy = cy[q];
      int const sz = cz[q];
      state(i + sx, j + sy, k + sz, q) = outgoing;
    }
  }
}

template <bool Even, bool Forced, typename Relaxation>
void LaunchRegularBox(amrex::Array4<Population> const& state, Box const& bx,
                      Relaxation relaxation,
                      amrex::GpuArray<Real, 3> const& force_impulse,
                      EquilibriumSponge const& sponge) {
  // Use the same thread block size as the batched collision kernel.
  ParallelFor<detail::aa_group_size>(
      bx, [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept {
        AdvanceCell<Even, Forced, false>(state, i, j, k, relaxation,
                                         force_impulse, sponge, 0.0);
      });
}

template <bool Even, bool Forced, bool Sponge, typename Relaxation>
void LaunchAABatchedImpl(DistributionFab& distribution,
                         detail::AACellGroup const* groups,
                         amrex::Long group_count, Relaxation relaxation,
                         amrex::GpuArray<Real, 3> const& force_impulse,
                         EquilibriumSponge const& sponge,
                         MultiFab const* sponge_strength) {
  if (group_count == 0) {
    return;
  }
  auto const states = distribution.arrays();
  auto const strengths = Sponge ? sponge_strength->const_arrays()
                                : decltype(sponge_strength->const_arrays()){};
  ParallelFor<detail::aa_group_size>(
      group_count * detail::aa_group_size,
      [=] AMREX_GPU_DEVICE(amrex::Long index) noexcept {
        auto const& group = groups[index / detail::aa_group_size];
        // Nonnegative offsets fit int by construction. Keep signed box origins.
        unsigned const cell = unsigned(group.first_cell) +
                              unsigned(index % detail::aa_group_size);
        if (cell >= unsigned(group.cell_count))
          return;
        unsigned const row = cell / unsigned(group.nx);
        unsigned const plane = row / unsigned(group.ny);
        int const i = group.lo_x + int(cell - row * group.nx);
        int const j = group.lo_y + int(row - plane * group.ny);
        int const k = group.lo_z + int(plane);
        Real const strength =
            Sponge ? strengths[group.strength_box](i, j, k, 0) : 0.;
        AdvanceCell<Even, Forced, Sponge>(states[group.local_box], i, j, k,
                                          relaxation, force_impulse, sponge,
                                          strength);
      });
}

template <bool Even, bool Forced, typename Relaxation>
void LaunchAA(DistributionFab& distribution, Relaxation relaxation,
              amrex::GpuArray<Real, 3> const& force_impulse,
              EquilibriumSponge const& sponge, MultiFab const* sponge_strength,
              detail::AAWorkBatch const* batch, bool fuse_small_boxes) {
  if (!batch && fuse_small_boxes) {
    // All valid cells participate. Reuse AMReX's layout without building
    // a per-thread-group table for complete boxes.
    auto const states = distribution.arrays();
    ParallelFor<detail::aa_group_size>(
        distribution,
        [=] AMREX_GPU_DEVICE(int box, int i, int j, int k) noexcept {
          AdvanceCell<Even, Forced, false>(states[box], i, j, k, relaxation,
                                           force_impulse, sponge, 0.0);
        });
    return;
  }
  if (!batch) {
    for (MFIter mfi(distribution, false); mfi.isValid(); ++mfi) {
      LaunchRegularBox<Even, Forced>(distribution[mfi].array(), mfi.validbox(),
                                     relaxation, force_impulse, sponge);
    }
    return;
  }
  if (!batch->regular_boxes.empty()) {
    auto const states = distribution.arrays();
    for (auto const& region : batch->regular_boxes) {
      LaunchRegularBox<Even, Forced>(states[region.local_box], region.cells,
                                     relaxation, force_impulse, sponge);
    }
  }
  LaunchAABatchedImpl<Even, Forced, false>(distribution, batch->regular.data(),
                                           batch->regular.size(), relaxation,
                                           force_impulse, sponge, nullptr);
  // LBM3D rejects positive Cs with a Type II sponge at construction.
  // Explicit Cs=0 dispatches to MolecularRelaxation and still uses this path.
  if constexpr (std::is_same_v<Relaxation, MolecularRelaxation>) {
    LaunchAABatchedImpl<Even, Forced, true>(
        distribution, batch->absorbed.data(), batch->absorbed.size(),
        relaxation, force_impulse, sponge, sponge_strength);
  } else {
    AMREX_ALWAYS_ASSERT(batch->absorbed.empty());
  }
}

} // namespace

// AA stores alternate time levels in two interpretations of the same f FAB.
// Even steps reverse each local population; odd steps gather the reversed
// populations, then scatter collision results to their neighboring locations.
void LBM3D::AdvanceAA(PopulationStepCorrection* correction,
                      bool old_step_even) {
  BL_PROFILE("LBM.LBM3D::AdvanceAA");
  DistributionFab& f = m_distribution;
  if (auto* stats = profile::current) {
    if (stats->steps++ == 0) {
      stats->boxes = f.IndexArray().size();
      for (int index : f.IndexArray())
        stats->cells += f.boxArray()[index].numPts();
      for (auto const& patches : m_aa_plan->sponge_patches)
        for (auto const& patch : patches)
          stats->sponge_patch_cells += patch.cells.numPts();
    }
  }
#if LBM_ENABLE_TEST_HOOKS
  auto* stats = profile::current;
  if (stats && correction && stats->steps == 1) {
    for (auto const& region : m_halo_exchange->Dependencies(false)) {
      for (auto const& box : region.remote_send_producers)
        stats->odd_producer_cells += box.numPts();
      for (auto const& box : region.after_remote_cells)
        stats->odd_interior_cells += box.numPts();
    }
  }
#endif
  Real const tau = m_tau;
  auto const force_impulse = m_force_impulse;
  auto const sponge = m_equilibrium_sponge;
  auto const* sponge_strength = m_sponge_strength.get();
  auto launch_collision = [&](detail::AAWorkBatch const* batch) {
    DispatchRelaxation(tau, m_relaxation, [&](auto relaxation) {
      if (old_step_even && m_has_body_force) {
        LaunchAA<true, true>(f, relaxation, force_impulse, sponge,
                             sponge_strength, batch,
                             m_aa_plan->fuse_small_boxes);
      } else if (old_step_even) {
        LaunchAA<true, false>(f, relaxation, force_impulse, sponge,
                              sponge_strength, batch,
                              m_aa_plan->fuse_small_boxes);
      } else if (m_has_body_force) {
        LaunchAA<false, true>(f, relaxation, force_impulse, sponge,
                              sponge_strength, batch,
                              m_aa_plan->fuse_small_boxes);
      } else {
        LaunchAA<false, false>(f, relaxation, force_impulse, sponge,
                               sponge_strength, batch,
                               m_aa_plan->fuse_small_boxes);
      }
    });
  };
  // Even corrections must update outgoing slots before forward packing.
  // Odd corrections can opt in because their only write follows Finish.
  bool const split = m_halo_exchange->HasRemoteExchange() &&
                     (!correction || (!old_step_even &&
                                      UsesMolecularRelaxation(m_relaxation) &&
                                      correction->AllowsOddCollisionSplit()));
  auto const streams =
      detail::AAStreamLayout::Plan(Gpu::numGpuStreams(), split);
#if LBM_ENABLE_TEST_HOOKS
  if (stats && correction && !old_step_even && streams.interior_count > 0)
    ++stats->corrected_odd_splits;
  profile::HostTimer const corrected_timer(
      old_step_even ? &profile::Metrics::corrected_even_s
                    : &profile::Metrics::corrected_odd_s,
      correction != nullptr);
#endif
  // Only identical ordered producer and interior boxes share launch lists.
  // Exchange directions and correction phases still follow the AA clock.
  int const parity =
      old_step_even || m_halo_exchange->m_shared_dependencies ? 0 : 1;
  if (streams.interior_count > 0) {
    // A corrected level needs only the odd dependency plan. A nonempty
    // stream vector also marks a built plan on ranks with no interior cells.
    if (m_aa_plan->interior[parity].empty()) {
      BuildAARegionGroups(parity, streams.interior_count);
      m_halo_exchange->ReleaseDependencies(parity);
    }
    Gpu::Device::resetStreamIndex();
    profile::StreamTimer const timer(&profile::Metrics::remote_collision_ms);
    launch_collision(&m_aa_plan->remote[parity]);
  } else {
    bool const batched = correction || !m_aa_plan->sponge_patches.empty();
    // A correction brackets the collision without changing its cell set.
    // The fused whole-level launch needs no explicit groups, even for IBM.
    bool const need_groups = batched && !m_aa_plan->fuse_small_boxes;
    if (need_groups && !m_aa_plan->all_cells_built) {
      BuildAACellGroups();
    }
    profile::HostTimer const timer(&profile::Metrics::fallback_launch_s);
    profile::StreamTimer const batched_timer(&profile::Metrics::batched_ms,
                                             batched);
    launch_collision(need_groups ? &m_aa_plan->all_cells : nullptr);
  }

  if (old_step_even) {
    if (correction) {
      correction->Apply(f, true);
    }
    m_halo_exchange->BeginFill();
  } else {
    m_halo_exchange->BeginScatterAA();
  }
  if (streams.interior_count > 0) {
    for (int stream = 0; stream < streams.interior_count; ++stream) {
      Gpu::Device::setStreamIndex(streams.Interior(stream));
      profile::StreamTimer const timer(&profile::Metrics::interior_stream_ms);
      launch_collision(&m_aa_plan->interior[parity][stream]);
    }
    Gpu::Device::resetStreamIndex();
  }
  m_halo_exchange->Finish(streams);
  if (correction && !old_step_even) {
    correction->Apply(f, false);
  }
  ApplyNonperiodicBoundaries(old_step_even);
}

} // namespace lbm3d
