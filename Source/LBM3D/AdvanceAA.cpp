#include "LBM3D.H"
#include "HaloExchange.H"

#include <AMReX_GpuLaunch.H>
#include <AMReX_MFIter.H>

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
            int const* cz, amrex::GpuArray<int, 19> const& opposite) noexcept {
  Real incoming[19];
  for (int q = 0; q < 19; ++q) {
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
  for (int q = 0; q < 19; ++q) {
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
              amrex::GpuArray<int, 19> const& opposite) {
  for (MFIter mfi(distribution, false); mfi.isValid(); ++mfi) {
    Box const& bx = mfi.validbox();
    auto const state = distribution[mfi].array();
    ParallelFor(bx, [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept {
      AdvanceCell<Even>(state, i, j, k, tau, weights, cx, cy, cz, opposite);
    });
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

  if (even) {
    LaunchAA<true>(f, tau_lev, wi_d, cx_d, cy_d, cz_d, opposite);
  } else {
    LaunchAA<false>(f, tau_lev, wi_d, cx_d, cy_d, cz_d, opposite);
  }

  if (even) {
    m_halo_exchange->Fill();
  } else {
    m_halo_exchange->ScatterAA();
  }
}

} // namespace lbm3d
