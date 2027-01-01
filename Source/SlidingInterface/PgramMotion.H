#ifndef LBM3D_SLIDING_PGRAM_MOTION_H_
#define LBM3D_SLIDING_PGRAM_MOTION_H_

#include "PgramRevolution.H"

namespace lbm3d::sliding::pgram {

// Change of the lab-frame ticket on a complete link between two poses.
// The arguments of post() are velocities in the rotating lattice. The
// same pose is used by both directions, with opposite endpoints.
struct Motion {
  Pose from, to;
  Phase rule;

  Motion(double spin, Phase phase)
      : from(pose(spin, 0, true)), to(pose(spin, spin, true)), rule(phase) {}

  Balance ray(Vec x, int q, Vec velocity) const {
    Vec const d = displacement(q), y = x + d;
    YZ const r{x.y, x.z};
    auto const u = from.toLocal({velocity.y, velocity.z}, r);
    double const f = post({1, velocity.x, u.y, u.z}, r, from, q);
    double const still = EquilibriumFromProjection(
        weight(q), dot(d, velocity), 1, velocity.x, velocity.y, velocity.z);
    return arrival(to, {y.y, y.z}, q) * f +
           Balance{1, d.x, d.y, d.z, y.y * d.z - y.z * d.y} * (-still);
  }

  Balance link(Vec mid, int q, Vec u) const {
    Vec const half = displacement(q) * .5;
    return ray(mid - half, q, u) +
           ray(mid + half, d3q19::opposite[q], u) * (-1.);
  }

  // Difference between the Euler flux on a swept panel and its value
  // at departure. First and second harmonics are integrated separately.
  Balance sweep(Vec r, Vec n, Vec u) const {
    double const a = rule == Phase::Start ? 0. : .5 * from.omega;
    double const b = rule == Phase::Integrated ? a : 0.;
    auto sinc = [](double x) { return x == 0 ? 1. : std::sin(x) / x; };
    double const c = std::cos(a) * sinc(b) - 1, s = std::sin(a) * sinc(b);
    double const cc = std::cos(2 * a) * sinc(2 * b) - 1,
                 ss = std::sin(2 * a) * sinc(2 * b);
    Vec const dn{0, c * n.y - s * n.z, c * n.z + s * n.y};
    double const m = dot(dn, u);
    auto const j = u * m + dn / 3.;
    double const l = r.y * u.z - r.z * u.y, t = -r.y * u.y - r.z * u.z;
    double const k = n.y * u.y + n.z * u.z, h = n.y * u.z - n.z * u.y;
    double const moment = (c * l + s * t) * u.x * n.x +
                          .5 * (cc * (l * k - t * h) + ss * (l * h + t * k));
    return {m, j.x, j.y, j.z, moment};
  }
};

// For D3Q19 the cubic equilibrium contains neither pure cubes
// (c_i^3=c_i) nor xyz (c_x c_y c_z=0). The Guo term is quadratic.
// Interpolate this polynomial exactly on the three coordinate planes,
// subtract the common axes and add back the origin. These are algebraic
// basis evaluations only. No additional fluid cells are visited.
struct Response {
  Balance value[19]{};

  void add(double factor, Response const& b) {
    for (int i = 0; i < 19; ++i)
      value[i] = value[i] + b.value[i] * factor;
  }

  void link(Motion const& p, Vec mid, int q, double volume) {
    for (int i = 0; i < 19; ++i)
      value[i] = value[i] + p.link(mid, q, displacement(i)) * volume;
  }

  void removeSweep(Motion const& p, Vec r, Vec n) {
    for (int i = 0; i < 19; ++i)
      value[i] = value[i] + p.sweep(r, n, displacement(i)) * (-1.);
  }

  AMREX_GPU_HOST_DEVICE Balance evaluate(double drho, Vec u) const {
    constexpr auto dx = d3q19::cx, dy = d3q19::cy, dz = d3q19::cz;
    double const rho = 1 + drho, x = u.x * u.x, y = u.y * u.y, z = u.z * u.z;
    Balance total =
        value[0] * (drho + rho * (x * y + y * z + x * z - x - y - z));
    for (int i = 1; i < 19; ++i) {
      double const a = .5 * (x + dx[i] * u.x), b = .5 * (y + dy[i] * u.y),
                   c = .5 * (z + dz[i] * u.z);
      double const f = dx[i]   ? (dy[i]   ? a * b
                                  : dz[i] ? a * c
                                          : a * (1 - y - z))
                       : dy[i] ? (dz[i] ? b * c : b * (1 - x - z))
                               : c * (1 - x - y);
      total = total + value[i] * (rho * f);
    }
    return total;
  }
};
} // namespace lbm3d::sliding::pgram
#endif
