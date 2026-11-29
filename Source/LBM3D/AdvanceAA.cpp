#include "LBM3D.H"
#include "HaloExchange.H"

#include <AMReX_GpuLaunch.H>
#include <AMReX_MFIter.H>

#include <Equilibrium.H>

using namespace amrex;

namespace lbm3d {

namespace {

// Interior cells need no incoming halo; boundary cells run after exchange.
enum class MacroRegion { Full, Interior, Boundary };

void UpdateMacroRegion(MultiFab const& f, MultiFab& macro,
                       int const* cx_d, int const* cy_d, int const* cz_d,
                       GpuArray<int, 19> opposite, bool flipped,
                       MacroRegion region);

} // namespace

// AA stores alternate time levels in two interpretations of the same f FAB.
// Even steps reverse each local population; odd steps gather the reversed
// populations, then scatter collision results to their neighboring locations.
void LBM3D::AdvanceAA() {
  MultiFab& f = m_distribution;
  MultiFab& macro = m_macro_state;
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
    auto const rho = macro[mfi].const_array(0);
    auto const u = macro[mfi].const_array(1);
    auto const v = macro[mfi].const_array(2);
    auto const w = macro[mfi].const_array(3);
    if (even) {
      ParallelFor(bx, [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept {
        Real incoming[19];
        for (int q = 0; q < 19; ++q) {
          incoming[q] = state(i, j, k, q);
        }
        Real const r = rho(i, j, k);
        Real const ux = u(i, j, k);
        Real const uy = v(i, j, k);
        Real const uz = w(i, j, k);
        for (int q = 0; q < 19; ++q) {
          Real const equilibrium = lbm3d::Equilibrium(
              wi_d[q], cx_d[q], cy_d[q], cz_d[q], r, ux, uy, uz);
          state(i, j, k, opposite[q]) =
              incoming[q] - (incoming[q] - equilibrium) / tau_lev;
        }
      });
    } else {
      ParallelFor(bx, [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept {
        Real incoming[19];
        for (int q = 0; q < 19; ++q) {
          int const sx = cx_d[q];
          int const sy = cy_d[q];
          int const sz = cz_d[q];
          incoming[q] = state(i - sx, j - sy, k - sz, opposite[q]);
        }
        Real const r = rho(i, j, k);
        Real const ux = u(i, j, k);
        Real const uy = v(i, j, k);
        Real const uz = w(i, j, k);
        for (int q = 0; q < 19; ++q) {
          Real const equilibrium = lbm3d::Equilibrium(
              wi_d[q], cx_d[q], cy_d[q], cz_d[q], r, ux, uy, uz);
          int const sx = cx_d[q];
          int const sy = cy_d[q];
          int const sz = cz_d[q];
          state(i + sx, j + sy, k + sz, q) =
              incoming[q] - (incoming[q] - equilibrium) / tau_lev;
        }
      });
    }
  }

  // Multiple remote peers leave enough receive time to hide the interior
  // macro update; a single peer does not offset the extra boundary launch.
  bool const overlap_macro = m_halo_exchange->hasMultipleIncomingPeers(!even);
  auto update_macro = [&](MacroRegion region) {
    UpdateMacroRegion(f, macro, cx_d, cy_d, cz_d, opposite, even, region);
  };
  if (!overlap_macro) {
    if (even) {
      m_halo_exchange->Fill();
    } else {
      m_halo_exchange->ScatterAA();
    }
    update_macro(MacroRegion::Full);
    return;
  }
  auto before_wait = [&] { update_macro(MacroRegion::Interior); };
  if (even) {
    m_halo_exchange->Fill(before_wait);
  } else {
    m_halo_exchange->ScatterAA(before_wait);
  }
  update_macro(MacroRegion::Boundary);
}

namespace {

void UpdateMacroRegion(MultiFab const& f, MultiFab& macro,
                       int const* cx_d, int const* cy_d, int const* cz_d,
                       GpuArray<int, 19> opposite, bool flipped,
                       MacroRegion region) {
  MFItInfo mfi_info;
  if (region == MacroRegion::Interior) {
    mfi_info.DisableDeviceSync();
  }
  for (MFIter mfi(macro, mfi_info); mfi.isValid(); ++mfi) {
    Box const& bx = mfi.validbox();
    auto const state = f[mfi].const_array();
    auto const rho = macro[mfi].array(0);
    auto const u = macro[mfi].array(1);
    auto const v = macro[mfi].array(2);
    auto const w = macro[mfi].array(3);
    auto const calculate = [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept {
      Real r = 0.0, m1 = 0.0, m2 = 0.0, m3 = 0.0;
      for (int q = 0; q < 19; ++q) {
        Real fq;
        if (flipped) {
          int const sx = cx_d[q];
          int const sy = cy_d[q];
          int const sz = cz_d[q];
          fq = state(i - sx, j - sy, k - sz, opposite[q]);
        } else {
          fq = state(i, j, k, q);
        }
        r += fq;
        m1 += cx_d[q] * fq;
        m2 += cy_d[q] * fq;
        m3 += cz_d[q] * fq;
      }
      rho(i, j, k) = r;
      u(i, j, k) = m1 / r;
      v(i, j, k) = m2 / r;
      w(i, j, k) = m3 / r;
    };
    if (region == MacroRegion::Full) {
      ParallelFor(bx, calculate);
      continue;
    }
    Box inner = bx;
    inner.grow(-1);
    if (region == MacroRegion::Interior) {
      if (inner.ok()) { ParallelFor(inner, calculate); }
    } else if (inner.ok()) {
      // Split the one-cell shell into six disjoint faces.
      Box xlo = bx;
      xlo.setBig(0, bx.smallEnd(0));
      Box xhi = bx;
      xhi.setSmall(0, bx.bigEnd(0));
      Box ylo = bx;
      ylo.setSmall(0, inner.smallEnd(0));
      ylo.setBig(0, inner.bigEnd(0));
      ylo.setBig(1, bx.smallEnd(1));
      Box yhi = bx;
      yhi.setSmall(0, inner.smallEnd(0));
      yhi.setBig(0, inner.bigEnd(0));
      yhi.setSmall(1, bx.bigEnd(1));
      Box zlo = inner;
      zlo.setSmall(2, bx.smallEnd(2));
      zlo.setBig(2, bx.smallEnd(2));
      Box zhi = inner;
      zhi.setSmall(2, bx.bigEnd(2));
      zhi.setBig(2, bx.bigEnd(2));
      Long const end_xlo = xlo.numPts();
      Long const end_xhi = end_xlo + xhi.numPts();
      Long const end_ylo = end_xhi + ylo.numPts();
      Long const end_yhi = end_ylo + yhi.numPts();
      Long const end_zlo = end_yhi + zlo.numPts();
      Long const end_zhi = end_zlo + zhi.numPts();
      ParallelFor(end_zhi, [=] AMREX_GPU_DEVICE(Long index) noexcept {
        GpuArray<int, 3> cell;
        if (index < end_xlo) {
          cell = xlo.atOffset3d(index);
        } else if (index < end_xhi) {
          cell = xhi.atOffset3d(index - end_xlo);
        } else if (index < end_ylo) {
          cell = ylo.atOffset3d(index - end_xhi);
        } else if (index < end_yhi) {
          cell = yhi.atOffset3d(index - end_ylo);
        } else if (index < end_zlo) {
          cell = zlo.atOffset3d(index - end_yhi);
        } else {
          cell = zhi.atOffset3d(index - end_zlo);
        }
        calculate(cell[0], cell[1], cell[2]);
      });
    } else {
      ParallelFor(bx, calculate);
    }
  }
}

} // namespace

} // namespace lbm3d
