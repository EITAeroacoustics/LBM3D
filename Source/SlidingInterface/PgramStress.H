#ifndef LBM3D_SLIDING_PGRAM_STRESS_H_
#define LBM3D_SLIDING_PGRAM_STRESS_H_
#include "Stress.H"

namespace lbm3d::sliding::pgram {
// Raw incoming tensor of the *deviation* from the rotating rest state.
// Local lattice velocities, not world-frame chord velocities, define Pi.
AMREX_GPU_HOST_DEVICE inline void receive(Stress& a, int q, double f) {
  constexpr auto x = d3q19::cx, y = d3q19::cy, z = d3q19::cz;
  a.xx += f * x[q] * x[q];
  a.yy += f * y[q] * y[q];
  a.zz += f * z[q] * z[q];
  a.xy += f * x[q] * y[q];
  a.xz += f * x[q] * z[q];
  a.yz += f * y[q] * z[q];
}
AMREX_GPU_HOST_DEVICE inline double magnitude(Stress a) {
  return std::sqrt(2. * (a.xx * a.xx + a.yy * a.yy + a.zz * a.zz +
                         2. * (a.xy * a.xy + a.xz * a.xz + a.yz * a.yz)));
}
struct Relax {
  double tau = 1, cs = 0;
  AMREX_GPU_HOST_DEVICE bool active() const { return tau != 1 || cs != 0; }
  AMREX_GPU_HOST_DEVICE double effective(Stress a, double rho) const {
    return cs == 0 ? tau
                   : .5 * (tau + std::sqrt(tau * tau +
                                           18 * cs * cs * magnitude(a) / rho));
  }
  AMREX_GPU_HOST_DEVICE static Stress reference(lbm3d::Moments u, YZ r,
                                                Pose p) {
    auto f = p.force(u, r);
    return {u.rho * (1. / 3 + u.ux * u.ux),
            u.rho * (1. / 3 + u.uy * u.uy) - u.uy * f[1],
            u.rho * (1. / 3 + u.uz * u.uz) - u.uz * f[2],
            u.ux * (u.rho * u.uy - .5 * f[1]),
            u.ux * (u.rho * u.uz - .5 * f[2]),
            u.rho * u.uy * u.uz - .5 * (u.uy * f[2] + u.uz * f[1])};
  }
  AMREX_GPU_HOST_DEVICE Stress collide(Stress d, double inverseVolume,
                                       lbm3d::Moments m, lbm3d::Moments rest,
                                       YZ r, Pose p,
                                       double* sampled = nullptr) const {
    Stress b = reference(rest, r, p);
    b.add(-1, reference(m, r, p));
    b.add(inverseVolume, d);
    Stress k{};
    double const local = effective(b, m.rho);
    if (sampled)
      *sampled = local;
    k.add(1 - 1 / local, b);
    return k;
  }
};
AMREX_GPU_HOST_DEVICE inline double kinetic(Stress k, lbm3d::Moments m, int q) {
  return k.population(q) + k.third(m, q);
}
struct TensorJet {
  Stress value{}, dx{}, dy{}, dz{};
  AMREX_GPU_HOST_DEVICE Stress at(double x, double y, double z) const {
    Stress v = value;
    v.add(x, dx);
    v.add(y, dy);
    v.add(z, dz);
    return v;
  }
  // Shift the origin before rotating the tensor and derivative index.
  AMREX_GPU_HOST_DEVICE void accumulate(TensorJet const& b, double w, double x,
                                        double y, double z) {
    value.add(w, b.at(x, y, z));
    dx.add(w, b.dx);
    dy.add(w, b.dy);
    dz.add(w, b.dz);
  }
  AMREX_GPU_HOST_DEVICE TensorJet rotate(YZ axis) const {
    Stress b{}, c{};
    b.add(axis.y, dy);
    b.add(-axis.z, dz);
    c.add(axis.z, dy);
    c.add(axis.y, dz);
    return {value.rotate(axis), dx.rotate(axis), b.rotate(axis),
            c.rotate(axis)};
  }
};
} // namespace lbm3d::sliding::pgram
#endif
