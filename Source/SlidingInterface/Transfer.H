#ifndef LBM3D_SLIDING_TRANSFER_H_
#define LBM3D_SLIDING_TRANSFER_H_

#include <Collision.H>
#include <cmath>

// Unit lattice step. Both sides have the same spacing. For tau=1 the
// post-collision state is determined by the recovered moments and Guo term.
namespace lbm3d::sliding {
using Real = amrex::Real;
struct YZ {
  Real y, z;
};
struct Pose {
  Real omega, c, s;
  // Frame velocity, Coriolis and radial factors for a centred unit step.
  // The original tau=1 experiments keep their infinitesimal-angle metrics.
  Real frameSpeed = omega, tangent = omega, radial = omega;
  AMREX_GPU_HOST_DEVICE YZ rotate(YZ r) const {
    return {c * r.y - s * r.z, s * r.y + c * r.z};
  }
  AMREX_GPU_HOST_DEVICE YZ inverse(YZ r) const {
    return {c * r.y + s * r.z, c * r.z - s * r.y};
  }
  AMREX_GPU_HOST_DEVICE YZ toLocal(YZ u, YZ r) const {
    auto v = inverse(u);
    return {v.y + frameSpeed * r.z, v.z - frameSpeed * r.y};
  }
  AMREX_GPU_HOST_DEVICE YZ toWorld(YZ v, YZ r) const {
    return rotate({v.y - frameSpeed * r.z, v.z + frameSpeed * r.y});
  }
  // Input is raw j/rho. Invert the implicit Coriolis half impulse.
  AMREX_GPU_HOST_DEVICE YZ recover(YZ raw, YZ r) const {
    Real const y = raw.y + 0.5 * tangent * radial * r.y;
    Real const z = raw.z + 0.5 * tangent * radial * r.z;
    Real const d = 1 + tangent * tangent;
    return {(y + tangent * z) / d, (z - tangent * y) / d};
  }
  AMREX_GPU_HOST_DEVICE YZ rawImpulse(YZ world) const {
    auto v = inverse(world);
    return {v.y - tangent * v.z, v.z + tangent * v.y};
  }
  AMREX_GPU_HOST_DEVICE amrex::GpuArray<Real, 3> force(Moments v, YZ r) const {
    return {0, v.rho * tangent * (2 * v.uz + radial * r.y),
            v.rho * tangent * (-2 * v.uy + radial * r.z)};
  }
};
inline Pose pose(Real omega, Real angle, bool discrete = false) {
  Pose p{omega, std::cos(angle), std::sin(angle)};
  if (discrete) {
    // At the arrival, the transverse momentum of a streamed population
    // equals cos(omega) times its actual chord in inertial space. Hence
    // the moment about x is identical at departure and arrival. Compute
    // 2(sec(omega)-1) as tangent*radial without subtracting near-equals.
    Real const c = std::cos(omega), s = std::sin(omega);
    p.frameSpeed = s;
    p.tangent = s / c;
    p.radial = 2 * s / (1 + c);
  }
  return p;
}
AMREX_GPU_HOST_DEVICE inline Real weight(int q) {
  constexpr auto w = d3q19::weight_numerators;
  return Real(w[q]) / d3q19::weight_denominator;
}
AMREX_GPU_HOST_DEVICE inline Real post(Moments v, YZ r, Pose p, int q) {
  constexpr auto x = d3q19::cx, y = d3q19::cy, z = d3q19::cz;
  Real const cu = x[q] * v.ux + y[q] * v.uy + z[q] * v.uz;
  return EquilibriumFromProjection(weight(q), cu, v.rho, v.ux, v.uy, v.uz) +
         GuoSourceFromProjection(cu, weight(q), x[q], y[q], z[q], v,
                                 p.force(v, r), 1.);
}

struct Balance {
  Real m, x, y, z, l;
  AMREX_GPU_HOST_DEVICE Balance operator+(Balance b) const {
    return {m + b.m, x + b.x, y + b.y, z + b.z, l + b.l};
  }
  AMREX_GPU_HOST_DEVICE Balance operator*(Real a) const {
    return {m * a, x * a, y * a, z * a, l * a};
  }
};
// Difference from ordinary streaming is measured at the actual next-step
// arrival, including the position-dependent contribution of one unit of mass.
AMREX_GPU_HOST_DEVICE inline Balance arrival(Pose p, YZ r, int q) {
  constexpr auto x = d3q19::cx, y = d3q19::cy, z = d3q19::cz;
  auto const u = p.toWorld(p.recover({Real(y[q]), Real(z[q])}, r), r);
  auto const a = p.rotate(r);
  return {1, Real(x[q]), u.y, u.z, a.y * u.z - a.z * u.y};
}
} // namespace lbm3d::sliding
#endif
