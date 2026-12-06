#include "LBM3D.H"
#include "Collision.H"
#include "HaloExchange.H"
#include "OpenBoundary.H"
#include "PhysicalPopulations.H"
#include "PopulationStepCorrection.H"
#include "WallBoundary.H"

#include <AMReX_GpuLaunch.H>
#include <AMReX_GpuDevice.H>
#include <AMReX_MFIter.H>

#include <BodyForce.H>
#include <D3Q19.H>
#include <Equilibrium.H>
#include <Moments.H>

using namespace amrex;

namespace lbm3d {

namespace {

template <bool Even, bool Forced, bool Damped>
AMREX_GPU_DEVICE AMREX_FORCE_INLINE void
AdvanceCell(amrex::Array4<Population> const& state, int i, int j, int k,
            Real tau, Real const* weights, int const* cx, int const* cy,
            int const* cz, amrex::GpuArray<int, d3q19::ndir> const& opposite,
            amrex::GpuArray<Real, 3> const& force_impulse,
            OpenBoundary::Sponge const& sponge) noexcept {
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
    moments = ApplyHalfForce(moments, force_impulse);
  }
  Real damping = 0.0;
  if constexpr (Damped) {
    int width = sponge.inlet_width;
    int distance = i - sponge.lo_x;
    if (distance >= width) {
      width = sponge.outlet_width;
      distance = sponge.hi_x - i;
    }
    if (distance < width) {
      Real const profile = Real(width - distance) / Real(width);
      damping = sponge.maximum_strength * profile * profile;
    }
  }
  for (int q = 0; q < d3q19::ndir; ++q) {
    Real post_collision =
        PostCollisionPopulation<Forced>(incoming[q], weights[q], cx[q], cy[q],
                                        cz[q], moments, tau, force_impulse);
    if constexpr (Damped) {
      if (damping > 0.0) {
        Real const far_field = Equilibrium(
            weights[q], cx[q], cy[q], cz[q], sponge.reference_density,
            sponge.reference_velocity[0], sponge.reference_velocity[1],
            sponge.reference_velocity[2]);
        post_collision += damping * (far_field - post_collision);
      }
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

template <bool Even, bool Forced, bool Damped>
void LaunchAAImpl(DistributionFab& distribution, Real tau, Real const* weights,
                  int const* cx, int const* cy, int const* cz,
                  amrex::GpuArray<int, d3q19::ndir> const& opposite,
                  amrex::GpuArray<Real, 3> const& force_impulse,
                  OpenBoundary::Sponge const& sponge) {
  for (MFIter mfi(distribution, false); mfi.isValid(); ++mfi) {
    Box const& bx = mfi.validbox();
    auto const state = distribution[mfi].array();
    ParallelFor(bx, [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept {
      AdvanceCell<Even, Forced, Damped>(state, i, j, k, tau, weights, cx, cy,
                                        cz, opposite, force_impulse, sponge);
    });
  }
}

template <bool Even, bool Forced, bool Damped>
void LaunchAABatchedImpl(DistributionFab& distribution,
                         detail::AACellGroup const* groups,
                         amrex::Long group_count, Real tau, Real const* weights,
                         int const* cx, int const* cy, int const* cz,
                         amrex::GpuArray<int, d3q19::ndir> const& opposite,
                         amrex::GpuArray<Real, 3> const& force_impulse,
                         OpenBoundary::Sponge const& sponge) {
  if (group_count == 0) {
    return;
  }
  constexpr int group_size = 128;
  auto const states = distribution.arrays();
  ParallelFor<group_size>(group_count * group_size,
                          [=] AMREX_GPU_DEVICE(amrex::Long index) noexcept {
                            auto const& group = groups[index / group_size];
                            int const cell =
                                group.first_cell + int(index % group_size);
                            if (cell >= group.cell_count) {
                              return;
                            }
                            int const i = group.lo_x + cell % group.nx;
                            int const plane = cell / group.nx;
                            int const j = group.lo_y + plane % group.ny;
                            int const k = group.lo_z + plane / group.ny;
                            AdvanceCell<Even, Forced, Damped>(
                                states[group.local_box], i, j, k, tau, weights,
                                cx, cy, cz, opposite, force_impulse, sponge);
                          });
}

template <bool Even, bool Forced>
void LaunchAA(DistributionFab& distribution, Real tau, Real const* weights,
              int const* cx, int const* cy, int const* cz,
              amrex::GpuArray<int, d3q19::ndir> const& opposite,
              amrex::GpuArray<Real, 3> const& force_impulse,
              OpenBoundary::Sponge const& sponge, bool batched,
              detail::AACellGroup const* groups, amrex::Long group_count) {
  if (sponge.inlet_width > 0 || sponge.outlet_width > 0) {
    if (batched) {
      LaunchAABatchedImpl<Even, Forced, true>(distribution, groups, group_count,
                                              tau, weights, cx, cy, cz,
                                              opposite, force_impulse, sponge);
    } else {
      LaunchAAImpl<Even, Forced, true>(distribution, tau, weights, cx, cy, cz,
                                       opposite, force_impulse, sponge);
    }
  } else {
    if (batched) {
      LaunchAABatchedImpl<Even, Forced, false>(
          distribution, groups, group_count, tau, weights, cx, cy, cz, opposite,
          force_impulse, sponge);
    } else {
      LaunchAAImpl<Even, Forced, false>(distribution, tau, weights, cx, cy, cz,
                                        opposite, force_impulse, sponge);
    }
  }
}

} // namespace

// AA stores alternate time levels in two interpretations of the same f FAB.
// Even steps reverse each local population; odd steps gather the reversed
// populations, then scatter collision results to their neighboring locations.
void LBM3D::AdvanceAA(PopulationStepCorrection* correction) {
  DistributionFab& f = m_distribution;
  // The completed-step count is also the AA storage parity.
  bool const even = (m_step % 2) == 0;
  Real const tau = m_tau;
  auto const* wi_d = m_weights_device.data();
  auto const* cx_d = m_cx_device.data();
  auto const* cy_d = m_cy_device.data();
  auto const* cz_d = m_cz_device.data();
  auto const opposite = m_opposite;
  auto const force_impulse = m_force_impulse;
  OpenBoundary::Sponge sponge;
  if (m_open_boundary) {
    sponge = m_open_boundary->SpongeProfile();
  }
  auto apply_boundaries = [&] {
    if (m_wall_boundary) {
      m_wall_boundary->Apply(even);
    }
    if (m_open_boundary) {
      PhysicalPopulationReader new_physical(wi_d, cx_d, cy_d, cz_d, opposite,
                                            even, force_impulse);
      m_open_boundary->Apply(even, new_physical);
    }
  };

  if (!correction && Gpu::numGpuStreams() >= 2 &&
      m_halo_exchange->HasRemoteExchange()) {
    int const interior_stream_count =
        Gpu::numGpuStreams() > 2 ? Gpu::numGpuStreams() - 2 : 1;
    if (!m_aa_region_groups_built) {
      BuildAARegionGroups(interior_stream_count);
    }
    auto collide_region = [&](auto const& groups) {
      auto const* group_data = groups.data();
      amrex::Long const group_count = groups.size();
      if (even && m_has_body_force) {
        LaunchAA<true, true>(f, tau, wi_d, cx_d, cy_d, cz_d, opposite,
                             force_impulse, sponge, true, group_data,
                             group_count);
      } else if (even) {
        LaunchAA<true, false>(f, tau, wi_d, cx_d, cy_d, cz_d, opposite,
                              force_impulse, sponge, true, group_data,
                              group_count);
      } else if (m_has_body_force) {
        LaunchAA<false, true>(f, tau, wi_d, cx_d, cy_d, cz_d, opposite,
                              force_impulse, sponge, true, group_data,
                              group_count);
      } else {
        LaunchAA<false, false>(f, tau, wi_d, cx_d, cy_d, cz_d, opposite,
                               force_impulse, sponge, true, group_data,
                               group_count);
      }
    };
    int const parity = even ? 0 : 1;
    Gpu::Device::resetStreamIndex();
    collide_region(m_aa_remote_groups[parity]);
    if (even) {
      m_halo_exchange->BeginFill();
    } else {
      m_halo_exchange->BeginScatterAA();
    }
    for (int stream = 0; stream < interior_stream_count; ++stream) {
      Gpu::Device::setStreamIndex(1 + stream);
      collide_region(m_aa_after_groups[parity][stream]);
    }
    Gpu::Device::resetStreamIndex();
    m_halo_exchange->Finish(interior_stream_count);
    apply_boundaries();
    return;
  }
  bool const batched = correction != nullptr;
  if (batched && !m_aa_groups_built) {
    BuildAACellGroups();
  }
  auto const* groups = m_aa_cell_groups.data();
  amrex::Long const group_count = m_aa_cell_groups.size();
  if (even && m_has_body_force) {
    LaunchAA<true, true>(f, tau, wi_d, cx_d, cy_d, cz_d, opposite,
                         force_impulse, sponge, batched, groups, group_count);
  } else if (even) {
    LaunchAA<true, false>(f, tau, wi_d, cx_d, cy_d, cz_d, opposite,
                          force_impulse, sponge, batched, groups, group_count);
  } else if (m_has_body_force) {
    LaunchAA<false, true>(f, tau, wi_d, cx_d, cy_d, cz_d, opposite,
                          force_impulse, sponge, batched, groups, group_count);
  } else {
    LaunchAA<false, false>(f, tau, wi_d, cx_d, cy_d, cz_d, opposite,
                           force_impulse, sponge, batched, groups, group_count);
  }

  if (correction && even) {
    correction->Apply(f, true);
  }
  if (even) {
    m_halo_exchange->BeginFill();
  } else {
    m_halo_exchange->BeginScatterAA();
  }
  m_halo_exchange->Finish();
  if (correction && !even) {
    correction->Apply(f, false);
  }
  apply_boundaries();
}

} // namespace lbm3d
