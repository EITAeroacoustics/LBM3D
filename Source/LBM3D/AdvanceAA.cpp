#include "LBM3D.H"
#include "AAWorkPlan.H"
#include "Collision.H"
#include "HaloExchange.H"
#include "OpenBoundary.H"
#include "PhysicalPopulations.H"
#include "PopulationStepCorrection.H"
#include "WallBoundary.H"

#include <AMReX_GpuLaunch.H>
#include <AMReX_GpuDevice.H>
#include <AMReX_MFIter.H>

#include "Forcing.H"
#include <D3Q19.H>
#include <Moments.H>

using namespace amrex;

namespace lbm3d {

namespace {

template <bool Even, bool Forced, bool Sponge>
AMREX_GPU_DEVICE AMREX_FORCE_INLINE void
AdvanceCell(amrex::Array4<Population> const& state, int i, int j, int k,
            Real tau, Real const* weights, int const* cx, int const* cy,
            int const* cz, amrex::GpuArray<int, d3q19::ndir> const& opposite,
            amrex::GpuArray<Real, 3> const& force_impulse,
            EquilibriumSponge const& sponge, Real strength) noexcept {
  if constexpr (Sponge) {
    if (strength == 0.0) {
      // Match the regular collision arithmetic on zero-valued patches.
      AdvanceCell<Even, Forced, false>(state, i, j, k, tau, weights, cx, cy, cz,
                                       opposite, force_impulse, sponge, 0.0);
      return;
    }
  }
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

  Moments moments = ComputeMoments(incoming, cx, cy, cz);
  if constexpr (Forced) {
    // Include Guo's half-step impulse before the Type II implicit moment
    // correction. Xu--Sagaut Eq. (26) has no separate physical body force.
    moments = ApplyHalfForce(moments, force_impulse);
  }
  if constexpr (Sponge) {
    moments = sponge.CorrectedMoments(moments, strength);
  }
  // All 19 reads finish before any write. Even reversal permutes local slots;
  // odd target A[q, x+c_q] was read by this cell as incoming[opposite[q]].
  // Each cell therefore writes exactly its own read-address set.
  for (int q = 0; q < d3q19::ndir; ++q) {
    Real post_collision =
        PostCollisionPopulation<Forced>(incoming[q], weights[q], cx[q], cy[q],
                                        cz[q], moments, tau, force_impulse);
    if constexpr (Sponge) {
      post_collision += sponge.SourcePopulation(weights[q], cx[q], cy[q], cz[q],
                                                moments, strength);
    }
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

template <bool Even, bool Forced>
void LaunchAAImpl(DistributionFab& distribution, Real tau, Real const* weights,
                  int const* cx, int const* cy, int const* cz,
                  amrex::GpuArray<int, d3q19::ndir> const& opposite,
                  amrex::GpuArray<Real, 3> const& force_impulse,
                  EquilibriumSponge const& sponge) {
  for (MFIter mfi(distribution, false); mfi.isValid(); ++mfi) {
    Box const& bx = mfi.validbox();
    auto const state = distribution[mfi].array();
    ParallelFor(bx, [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept {
      AdvanceCell<Even, Forced, false>(state, i, j, k, tau, weights, cx, cy, cz,
                                       opposite, force_impulse, sponge, 0.0);
    });
  }
}

template <bool Even, bool Forced, bool Sponge>
void LaunchAABatchedImpl(DistributionFab& distribution,
                         detail::AACellGroup const* groups,
                         amrex::Long group_count, Real tau, Real const* weights,
                         int const* cx, int const* cy, int const* cz,
                         amrex::GpuArray<int, d3q19::ndir> const& opposite,
                         amrex::GpuArray<Real, 3> const& force_impulse,
                         EquilibriumSponge const& sponge,
                         MultiFab const* sponge_strength) {
  if (group_count == 0) {
    return;
  }
  auto const states = distribution.arrays();
  if constexpr (Sponge) {
    auto const strengths = sponge_strength->const_arrays();
    ParallelFor<detail::aa_group_size>(
        group_count * detail::aa_group_size,
        [=] AMREX_GPU_DEVICE(amrex::Long index) noexcept {
          auto const& group = groups[index / detail::aa_group_size];
          int const cell =
              group.first_cell + int(index % detail::aa_group_size);
          if (cell >= group.cell_count) {
            return;
          }
          int const i = group.lo_x + cell % group.nx;
          int const plane = cell / group.nx;
          int const j = group.lo_y + plane % group.ny;
          int const k = group.lo_z + plane / group.ny;
          Real const strength = strengths[group.strength_box](i, j, k, 0);
          AdvanceCell<Even, Forced, true>(states[group.local_box], i, j, k, tau,
                                          weights, cx, cy, cz, opposite,
                                          force_impulse, sponge, strength);
        });
  } else {
    ParallelFor<detail::aa_group_size>(
        group_count * detail::aa_group_size,
        [=] AMREX_GPU_DEVICE(amrex::Long index) noexcept {
          auto const& group = groups[index / detail::aa_group_size];
          int const cell =
              group.first_cell + int(index % detail::aa_group_size);
          if (cell >= group.cell_count) {
            return;
          }
          int const i = group.lo_x + cell % group.nx;
          int const plane = cell / group.nx;
          int const j = group.lo_y + plane % group.ny;
          int const k = group.lo_z + plane / group.ny;
          AdvanceCell<Even, Forced, false>(states[group.local_box], i, j, k,
                                           tau, weights, cx, cy, cz, opposite,
                                           force_impulse, sponge, 0.0);
        });
  }
}

template <bool Even, bool Forced>
void LaunchAA(DistributionFab& distribution, Real tau, Real const* weights,
              int const* cx, int const* cy, int const* cz,
              amrex::GpuArray<int, d3q19::ndir> const& opposite,
              amrex::GpuArray<Real, 3> const& force_impulse,
              EquilibriumSponge const& sponge, MultiFab const* sponge_strength,
              bool batched, detail::AACellGroup const* regular_groups,
              amrex::Long regular_count,
              detail::AACellGroup const* sponge_groups,
              amrex::Long sponge_count) {
  if (batched) {
    LaunchAABatchedImpl<Even, Forced, false>(
        distribution, regular_groups, regular_count, tau, weights, cx, cy, cz,
        opposite, force_impulse, sponge, nullptr);
    LaunchAABatchedImpl<Even, Forced, true>(
        distribution, sponge_groups, sponge_count, tau, weights, cx, cy, cz,
        opposite, force_impulse, sponge, sponge_strength);
  } else {
    LaunchAAImpl<Even, Forced>(distribution, tau, weights, cx, cy, cz, opposite,
                               force_impulse, sponge);
  }
}

} // namespace

// AA stores alternate time levels in two interpretations of the same f FAB.
// Even steps reverse each local population; odd steps gather the reversed
// populations, then scatter collision results to their neighboring locations.
void LBM3D::AdvanceAA(PopulationStepCorrection* correction,
                      bool old_step_even) {
  DistributionFab& f = m_distribution;
  Real const tau = m_tau;
  auto const* wi_d = m_weights_device.data();
  auto const* cx_d = m_cx_device.data();
  auto const* cy_d = m_cy_device.data();
  auto const* cz_d = m_cz_device.data();
  auto const opposite = m_opposite;
  auto const force_impulse = m_force_impulse;
  auto const sponge = m_equilibrium_sponge;
  auto const* sponge_strength = m_sponge_strength.get();
  auto launch_collision =
      [&](bool batched, detail::AACellGroup const* regular_groups,
          amrex::Long regular_count, detail::AACellGroup const* sponge_groups,
          amrex::Long sponge_count) {
        if (old_step_even && m_has_body_force) {
          LaunchAA<true, true>(f, tau, wi_d, cx_d, cy_d, cz_d, opposite,
                               force_impulse, sponge, sponge_strength, batched,
                               regular_groups, regular_count, sponge_groups,
                               sponge_count);
        } else if (old_step_even) {
          LaunchAA<true, false>(f, tau, wi_d, cx_d, cy_d, cz_d, opposite,
                                force_impulse, sponge, sponge_strength, batched,
                                regular_groups, regular_count, sponge_groups,
                                sponge_count);
        } else if (m_has_body_force) {
          LaunchAA<false, true>(f, tau, wi_d, cx_d, cy_d, cz_d, opposite,
                                force_impulse, sponge, sponge_strength, batched,
                                regular_groups, regular_count, sponge_groups,
                                sponge_count);
        } else {
          LaunchAA<false, false>(f, tau, wi_d, cx_d, cy_d, cz_d, opposite,
                                 force_impulse, sponge, sponge_strength,
                                 batched, regular_groups, regular_count,
                                 sponge_groups, sponge_count);
        }
      };
  auto apply_boundaries = [&] {
    if (m_wall_boundary) {
      m_wall_boundary->Apply(old_step_even);
    }
    if (m_open_boundary) {
      PhysicalPopulationReader new_physical(wi_d, cx_d, cy_d, cz_d, opposite,
                                            old_step_even, force_impulse);
      m_open_boundary->Apply(old_step_even, new_physical);
    }
  };

  if (!correction && Gpu::numGpuStreams() >= 2 &&
      m_halo_exchange->HasRemoteExchange()) {
    int const interior_stream_count =
        Gpu::numGpuStreams() > 2 ? Gpu::numGpuStreams() - 2 : 1;
    if (!m_aa_plan->region_groups_built) {
      BuildAARegionGroups(interior_stream_count);
    }
    auto collide_region = [&](auto const& regular, auto const& absorbed) {
      launch_collision(true, regular.data(), regular.size(), absorbed.data(),
                       absorbed.size());
    };
    int const parity = old_step_even ? 0 : 1;
    Gpu::Device::resetStreamIndex();
    collide_region(m_aa_plan->remote_groups[parity],
                   m_aa_plan->remote_sponge_groups[parity]);
    if (old_step_even) {
      m_halo_exchange->BeginFill();
    } else {
      m_halo_exchange->BeginScatterAA();
    }
    for (int stream = 0; stream < interior_stream_count; ++stream) {
      Gpu::Device::setStreamIndex(1 + stream);
      collide_region(m_aa_plan->after_groups[parity][stream],
                     m_aa_plan->after_sponge_groups[parity][stream]);
    }
    Gpu::Device::resetStreamIndex();
    m_halo_exchange->Finish(interior_stream_count);
    apply_boundaries();
    return;
  }
  bool const batched = correction != nullptr || sponge_strength != nullptr;
  if (batched && !m_aa_plan->all_cells_built) {
    BuildAACellGroups();
  }
  launch_collision(
      batched, m_aa_plan->all_cells.data(), m_aa_plan->all_cells.size(),
      m_aa_plan->all_sponge_cells.data(), m_aa_plan->all_sponge_cells.size());

  if (correction && old_step_even) {
    correction->Apply(f, true);
  }
  if (old_step_even) {
    m_halo_exchange->BeginFill();
  } else {
    m_halo_exchange->BeginScatterAA();
  }
  m_halo_exchange->Finish();
  if (correction && !old_step_even) {
    correction->Apply(f, false);
  }
  apply_boundaries();
}

} // namespace lbm3d
