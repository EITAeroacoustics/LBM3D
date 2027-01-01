#ifndef LBM3D_SMAGORINSKY_H_
#define LBM3D_SMAGORINSKY_H_

#include "Moments.H"

#include <AMReX_GpuContainers.H>
#include <cmath>

namespace lbm3d {

// cs_squared stores (Cs * filter_width_ratio)^2. Level spacing is included
// in tau and in the per-step impulse. Use physical, decoded incoming f_q.
struct SmagorinskyRelaxation {
  amrex::Real tau;
  amrex::Real cs_squared;

  template <bool Forced>
  AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE amrex::Real
  EffectiveTau(amrex::Real const* incoming, Moments const& moments,
               int const* cx, int const* cy, int const* cz,
               amrex::GpuArray<amrex::Real, 3> const& impulse,
               amrex::Real* raw_shear = nullptr) const noexcept {
    using amrex::Real;
    Real xx = 0, yy = 0, zz = 0, xy = 0, xz = 0, yz = 0;
    for (int q = 1; q < d3q19::ndir; ++q) {
      Real const value = incoming[q];
      xx += value * (cx[q] * cx[q]);
      yy += value * (cy[q] * cy[q]);
      zz += value * (cz[q] * cz[q]);
      xy += value * (cx[q] * cy[q]);
      xz += value * (cx[q] * cz[q]);
      yz += value * (cy[q] * cz[q]);
    }
    // Profiles use the original xy and zy expression order after this sum.
    if (raw_shear) {
      raw_shear[0] = xy;
      raw_shear[1] = yz;
    }
    // The cubic equilibrium terms are odd and vanish in the second moment.
    auto const [rho, ux, uy, uz] = moments;
    xx -= rho * (1.0 / 3.0 + ux * ux);
    yy -= rho * (1.0 / 3.0 + uy * uy);
    zz -= rho * (1.0 / 3.0 + uz * uz);
    xy -= rho * ux * uy;
    xz -= rho * ux * uz;
    yz -= rho * uy * uz;
    if constexpr (Forced) {
      // Half the second moment of the unprefactored Guo source.
      xx += ux * impulse[0];
      yy += uy * impulse[1];
      zz += uz * impulse[2];
      xy += 0.5 * (ux * impulse[1] + uy * impulse[0]);
      xz += 0.5 * (ux * impulse[2] + uz * impulse[0]);
      yz += 0.5 * (uy * impulse[2] + uz * impulse[1]);
    }
    Real const norm = std::sqrt(2.0 * (xx * xx + yy * yy + zz * zz +
                                       2.0 * (xy * xy + xz * xz + yz * yz)));
    Real const stress = 18.0 * cs_squared * norm / rho;
#if defined(__FMA__) && !defined(AMREX_USE_GPU)
    // Match the device rounding of the discriminant in AA and wall sampling.
    Real const discriminant = std::fma(tau, tau, stress);
#else
    Real const discriminant = tau * tau + stress;
#endif
    return 0.5 * (tau + std::sqrt(discriminant));
  }
};

} // namespace lbm3d
#endif
