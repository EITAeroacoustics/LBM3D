#include "LBM3D.H"
#include "HaloExchange.H"

#include <AMReX_GpuLaunch.H>
#include <AMReX_MFIter.H>

#include <Equilibrium.H>
#include <Moments.H>

using namespace amrex;

namespace lbm3d {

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

  for (MFIter mfi(f, false); mfi.isValid(); ++mfi) {
    Box const& bx = mfi.validbox();
    auto const state = f[mfi].array();
    if (even) {
      ParallelFor(bx, [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept {
        Real incoming[19];
        for (int q = 0; q < 19; ++q) {
          incoming[q] = DecodePopulation(state(i, j, k, q), wi_d[q]);
        }
        Moments const moments =
            ComputeMoments(incoming, cx_d, cy_d, cz_d);
        for (int q = 0; q < 19; ++q) {
          Real const equilibrium = lbm3d::Equilibrium(
              wi_d[q], cx_d[q], cy_d[q], cz_d[q], moments.rho,
              moments.ux, moments.uy, moments.uz);
          state(i, j, k, opposite[q]) = EncodePopulation(
              incoming[q] - (incoming[q] - equilibrium) / tau_lev,
              wi_d[q]);
        }
      });
    } else {
      ParallelFor(bx, [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept {
        Real incoming[19];
        for (int q = 0; q < 19; ++q) {
          int const sx = cx_d[q];
          int const sy = cy_d[q];
          int const sz = cz_d[q];
          incoming[q] = DecodePopulation(
              state(i - sx, j - sy, k - sz, opposite[q]), wi_d[q]);
        }
        Moments const moments =
            ComputeMoments(incoming, cx_d, cy_d, cz_d);
        for (int q = 0; q < 19; ++q) {
          Real const equilibrium = lbm3d::Equilibrium(
              wi_d[q], cx_d[q], cy_d[q], cz_d[q], moments.rho,
              moments.ux, moments.uy, moments.uz);
          int const sx = cx_d[q];
          int const sy = cy_d[q];
          int const sz = cz_d[q];
          state(i + sx, j + sy, k + sz, q) = EncodePopulation(
              incoming[q] - (incoming[q] - equilibrium) / tau_lev,
              wi_d[q]);
        }
      });
    }
  }

  if (even) {
    m_halo_exchange->Fill();
  } else {
    m_halo_exchange->ScatterAA();
  }
}

} // namespace lbm3d
