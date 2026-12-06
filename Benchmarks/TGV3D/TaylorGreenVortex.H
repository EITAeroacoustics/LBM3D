#ifndef LBM3D_TGV3D_TAYLOR_GREEN_VORTEX_H_
#define LBM3D_TGV3D_TAYLOR_GREEN_VORTEX_H_

#include <AMReX_Geometry.H>
#include <AMReX_Math.H>

#include <array>

static_assert(AMREX_SPACEDIM == 3, "TGV3D requires a 3D AMReX build");

// Standard three-dimensional Taylor-Green initial field on a periodic cube.
// U0, grid size and MPI decomposition come from the input and launch command.
namespace tgv3d {

struct InitialState {
  amrex::Real rho;
  amrex::Real ux;
  amrex::Real uy;
  amrex::Real uz;
};

inline InitialState InitializeCell(int i, int j, int k,
                                   std::array<amrex::Real, 3> const& prob_lo,
                                   std::array<amrex::Real, 3> const& prob_hi,
                                   std::array<amrex::Real, 3> const& dx,
                                   amrex::Real u0) {
  constexpr amrex::Real rho0 = 1.0;
  constexpr amrex::Real cs2 = 1.0 / 3.0;
  const amrex::Real two_pi = 2.0 * amrex::Math::pi<amrex::Real>();
  const amrex::Real kx = two_pi / (prob_hi[0] - prob_lo[0]);
  const amrex::Real ky = two_pi / (prob_hi[1] - prob_lo[1]);
  const amrex::Real kz = two_pi / (prob_hi[2] - prob_lo[2]);

  const amrex::Real x = prob_lo[0] + (i + 0.5) * dx[0];
  const amrex::Real y = prob_lo[1] + (j + 0.5) * dx[1];
  const amrex::Real z = prob_lo[2] + (k + 0.5) * dx[2];
  const auto sx = amrex::Math::sincos(kx * x);
  const auto sy = amrex::Math::sincos(ky * y);
  const auto sz = amrex::Math::sincos(kz * z);

  amrex::Real const ux = u0 * sx.first * sy.second * sz.second;
  amrex::Real const uy = -u0 * sx.second * sy.first * sz.second;

  const amrex::Real pressure = rho0 * u0 * u0 / 16.0 *
                               (amrex::Math::sincos(2.0 * kx * x).second +
                                amrex::Math::sincos(2.0 * ky * y).second) *
                               (amrex::Math::sincos(2.0 * kz * z).second + 2.0);
  return {rho0 + pressure / cs2, ux, uy, 0.0};
}

} // namespace tgv3d

#endif
