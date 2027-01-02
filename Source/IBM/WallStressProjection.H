#ifndef LBM3D_IBM_WALL_STRESS_PROJECTION_H_
#define LBM3D_IBM_WALL_STRESS_PROJECTION_H_
#include <D3Q19.H>
#include <Equilibrium.H>
#include <Moments.H>
#include <ReflectedTransportData.H>
#include <cmath>

namespace lbm3d::ibm::detail {

// J uses the second-order reconstruction with mixed shear removed.
// The analytic test harness can retain the mixed part for shear diffusion.
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE void
ReconstructWallCell(double* f, case_io::Point3 const& n, bool filter) noexcept {
  constexpr auto x = d3q19::cx, y = d3q19::cy, z = d3q19::cz;
  constexpr auto weights = d3q19::weight_numerators;
  auto const m = ComputeMoments(f, x, y, z);
  double xx = 0, xy = 0, xz = 0, yy = 0, yz = 0, zz = 0;
  for (int q = 0; q < d3q19::ndir; ++q) {
    double const w = double(weights[q]) / d3q19::weight_denominator;
    double const eq = Equilibrium(w, x[q], y[q], z[q], m.rho, m.ux, m.uy, m.uz);
    double const d = f[q] - eq;
    f[q] = eq;
    xx += d * x[q] * x[q];
    xy += d * x[q] * y[q];
    xz += d * x[q] * z[q];
    yy += d * y[q] * y[q];
    yz += d * y[q] * z[q];
    zz += d * z[q] * z[q];
  }
  // Split Pi into (n tensor t + t tensor n) and the complementary
  // normal-normal and in-plane block.
  // Keep the same dot product contraction order after inlining on CPU and GPU.
  auto project = [&](double a, double b, double c) {
    return std::fma(c, n[2], std::fma(a, n[0], b * n[1]));
  };
  double tx = project(xx, xy, xz);
  double ty = project(xy, yy, yz);
  double tz = project(xz, yz, zz);
  double const nn = project(tx, ty, tz);
  tx -= nn * n[0];
  ty -= nn * n[1];
  tz -= nn * n[2];
  for (int q = 0; q < d3q19::ndir; ++q) {
    double const w = double(weights[q]) / d3q19::weight_denominator;
    double const trace = (xx + yy + zz) / 3.;
    double const scale = 4.5 * w;
    double const projection =
        xx * x[q] * x[q] + yy * y[q] * y[q] + zz * z[q] * z[q] - trace +
        2. * (xy * x[q] * y[q] + xz * x[q] * z[q] + yz * y[q] * z[q]);
    double const shear = 9. * w * (x[q] * tx + y[q] * ty + z[q] * tz) *
                         (x[q] * n[0] + y[q] * n[1] + z[q] * n[2]);
    // Round shear before subtraction on both backends. A one-ulp density
    // change here can be amplified by the PGE pressure gradient.
    f[q] += std::fma(scale, projection, filter ? -shear : 0.);
  }
}

} // namespace lbm3d::ibm::detail
#endif
