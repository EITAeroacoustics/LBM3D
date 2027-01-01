#ifndef LBM3D_SLIDING_STRESS_H_
#define LBM3D_SLIDING_STRESS_H_

#include "Transfer.H"

namespace lbm3d::sliding {

// Six independent components of the post-collision second moment relative
// to f_eq + G/2. G is the unprefactored Guo impulse. On matched grids the
// donor has already applied its own local relaxation, exactly once.
struct Stress {
  Real xx, yy, zz, xy, xz, yz;
  AMREX_GPU_HOST_DEVICE void add(Real a, Stress v) {
    xx += a * v.xx;
    yy += a * v.yy;
    zz += a * v.zz;
    xy += a * v.xy;
    xz += a * v.xz;
    yz += a * v.yz;
  }
  AMREX_GPU_HOST_DEVICE Stress rotate(YZ axis) const {
    // axis is the donor y unit vector expressed in receiver coordinates.
    Real const c = axis.y, s = axis.z;
    return {xx,
            c * c * yy + s * s * zz - 2 * c * s * yz,
            s * s * yy + c * c * zz + 2 * c * s * yz,
            c * xy - s * xz,
            s * xy + c * xz,
            c * s * (yy - zz) + (c * c - s * s) * yz};
  }
  AMREX_GPU_HOST_DEVICE Real third(Moments v, int q) const {
    constexpr auto x = d3q19::cx, y = d3q19::cy, z = d3q19::cz;
    Real const cu = x[q] * v.ux + y[q] * v.uy + z[q] * v.uz;
    Real const ukc = v.ux * (xx * x[q] + xy * y[q] + xz * z[q]) +
                     v.uy * (xy * x[q] + yy * y[q] + yz * z[q]) +
                     v.uz * (xz * x[q] + yz * y[q] + zz * z[q]);
    return 3. * cu * population(q) - 9. * weight(q) * ukc;
  }
  AMREX_GPU_HOST_DEVICE Real population(int q) const {
    constexpr auto x = d3q19::cx, y = d3q19::cy, z = d3q19::cz;
    Real const cc =
        x[q] * x[q] * xx + y[q] * y[q] * yy + z[q] * z[q] * zz +
        2 * (x[q] * y[q] * xy + x[q] * z[q] * xz + y[q] * z[q] * yz);
    return 4.5 * weight(q) * (cc - (xx + yy + zz) / 3.);
  }
};
} // namespace lbm3d::sliding
#endif
