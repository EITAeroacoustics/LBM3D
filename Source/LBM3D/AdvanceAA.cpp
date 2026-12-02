#include "LBM3D.H"
#include "HaloExchange.H"
#include "WallBoundary.H"

#include <AMReX_GpuLaunch.H>
#include <AMReX_GpuDevice.H>
#include <AMReX_MFIter.H>

#include <D3Q19.H>
#include <Equilibrium.H>
#include <Moments.H>

using namespace amrex;

namespace lbm3d {

namespace {

AMREX_GPU_DEVICE AMREX_FORCE_INLINE Real CollideBGK(Real incoming,
                                                    Real equilibrium,
                                                    Real tau) noexcept {
  return incoming - (incoming - equilibrium) / tau;
}

template <bool Even>
AMREX_GPU_DEVICE AMREX_FORCE_INLINE void
AdvanceCell(amrex::Array4<Population> const& state, int i, int j, int k,
            Real tau, Real const* weights, int const* cx, int const* cy,
            int const* cz,
            amrex::GpuArray<int, d3q19::ndir> const& opposite) noexcept {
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

  Moments const moments = ComputeMoments(incoming, cx, cy, cz);
  for (int q = 0; q < d3q19::ndir; ++q) {
    Real const equilibrium =
        lbm3d::Equilibrium(weights[q], cx[q], cy[q], cz[q], moments.rho,
                           moments.ux, moments.uy, moments.uz);
    Population const outgoing =
        EncodePopulation(CollideBGK(incoming[q], equilibrium, tau), weights[q]);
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

template <bool Even>
void LaunchAA(DistributionFab& distribution, Real tau, Real const* weights,
              int const* cx, int const* cy, int const* cz,
              amrex::GpuArray<int, d3q19::ndir> const& opposite) {
  for (MFIter mfi(distribution, false); mfi.isValid(); ++mfi) {
    Box const& bx = mfi.validbox();
    auto const state = distribution[mfi].array();
    ParallelFor(bx, [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept {
      AdvanceCell<Even>(state, i, j, k, tau, weights, cx, cy, cz, opposite);
    });
  }
}

template <bool Even>
void LaunchAARegion(DistributionFab& distribution, Real tau,
                    Real const* weights, int const* cx, int const* cy,
                    int const* cz,
                    amrex::GpuArray<int, d3q19::ndir> const& opposite,
                    HaloExchange::AADependencyPlan const& dependencies,
                    bool remote_producers, int interior_stream_count) {
  MFItInfo mfi_info;
  if (!remote_producers) {
    mfi_info.DisableDeviceSync().SetNumStreams(1);
  }
  for (MFIter mfi(distribution, mfi_info); mfi.isValid(); ++mfi) {
    auto const state = distribution[mfi].array();
    if (!remote_producers) {
      // Reserve stream zero for outgoing staging. Other streams advance cells
      // that cannot affect the outgoing buffer.
      Gpu::Device::setStreamIndex(1 + mfi.index() % interior_stream_count);
    }
    auto const& regions = dependencies[mfi.index()];
    auto const& cells = remote_producers ? regions.remote_send_producers
                                         : regions.after_remote_cells;
    for (Box const& box : cells) {
      ParallelFor(box, [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept {
        AdvanceCell<Even>(state, i, j, k, tau, weights, cx, cy, cz, opposite);
      });
    }
  }
}

} // namespace

// AA stores alternate time levels in two interpretations of the same f FAB.
// Even steps reverse each local population; odd steps gather the reversed
// populations, then scatter collision results to their neighboring locations.
void LBM3D::AdvanceAA() {
  DistributionFab& f = m_distribution;
  // The completed-step count is also the AA storage parity.
  bool const even = (m_step % 2) == 0;
  Real const tau_lev = m_tau;
  auto const* wi_d = m_weights_device.data();
  auto const* cx_d = m_cx_device.data();
  auto const* cy_d = m_cy_device.data();
  auto const* cz_d = m_cz_device.data();
  auto const opposite = m_opposite;

  if (Gpu::numGpuStreams() >= 2 && m_halo_exchange->HasRemoteExchange()) {
    int const interior_stream_count =
        Gpu::numGpuStreams() > 2 ? Gpu::numGpuStreams() - 2 : 1;
    auto collide_region = [&](bool boundary) {
      auto const& dependencies = m_halo_exchange->Dependencies(even);
      if (even) {
        LaunchAARegion<true>(f, tau_lev, wi_d, cx_d, cy_d, cz_d, opposite,
                             dependencies, boundary, interior_stream_count);
      } else {
        LaunchAARegion<false>(f, tau_lev, wi_d, cx_d, cy_d, cz_d, opposite,
                              dependencies, boundary, interior_stream_count);
      }
    };
    collide_region(true);
    if (even) {
      m_halo_exchange->BeginFill();
    } else {
      m_halo_exchange->BeginScatterAA();
    }
    collide_region(false);
    m_halo_exchange->Finish(interior_stream_count);
    if (m_wall_boundary) {
      m_wall_boundary->Apply(even);
    }
    return;
  }
  if (even) {
    LaunchAA<true>(f, tau_lev, wi_d, cx_d, cy_d, cz_d, opposite);
  } else {
    LaunchAA<false>(f, tau_lev, wi_d, cx_d, cy_d, cz_d, opposite);
  }

  if (even) {
    m_halo_exchange->BeginFill();
  } else {
    m_halo_exchange->BeginScatterAA();
  }
  m_halo_exchange->Finish();
  if (m_wall_boundary) {
    m_wall_boundary->Apply(even);
  }
}

} // namespace lbm3d
