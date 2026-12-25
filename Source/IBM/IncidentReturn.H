#ifndef LBM3D_IBM_INCIDENT_RETURN_H_
#define LBM3D_IBM_INCIDENT_RETURN_H_
#include "WallReturn.H"
#include <Equilibrium.H>
#include <Moments.H>
#include <algorithm>
#include <cmath>

namespace lbm3d::ibm::detail {
#if LBM_ENABLE_TEST_HOOKS
struct IncidentAccess {
  static void Check(WallReturn const& plan, int steps);
};
#endif
} // namespace lbm3d::ibm::detail

namespace lbm3d::ibm::detail::incident {
using Point = WallReturn::Point;
using Bin = WallReturn::IncidentBin;
using Site = WallReturn::IncidentSite;

AMREX_GPU_HOST_DEVICE inline double Dot(Point const& a,
                                        Point const& b) noexcept {
  return a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
}
AMREX_GPU_HOST_DEVICE inline Point Velocity(int q) noexcept {
  constexpr auto x = d3q19::cx, y = d3q19::cy, z = d3q19::cz;
  return {double(x[q]), double(y[q]), double(z[q])};
}
AMREX_GPU_HOST_DEVICE inline Point Tangent(Point v, Point const& n) noexcept {
  double const un = Dot(v, n);
  for (int d = 0; d < 3; ++d)
    v[d] -= un * n[d];
  return v;
}

// Host-only static quadrature. Directions are in increasing outgoing order.
inline Site Prepare(Bin const* bins, int begin, int end) {
  Site site{};
  site.begin = begin;
  site.end = end;
  constexpr auto weights = d3q19::weight_numerators;
  for (int i = begin; i < end; ++i) {
    auto const& b = bins[i];
    double const v = weights[b.q] * b.volume;
    double const w = v / d3q19::weight_denominator;
    auto const c = Velocity(b.q);
    site.norm += v;
    site.sum += w;
    for (int d = 0; d < 3; ++d)
      site.mean[d] += w * c[d];
  }
  AMREX_ALWAYS_ASSERT(site.sum > 0. && std::isfinite(site.sum));
  return site;
}

// Specializing J removes a runtime prior and the intermediate output
// store. Preserve those two FP64 rounding boundaries: otherwise CUDA can
// contract the next addition with a product from the preceding stage.
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE double AddRounded(double a,
                                                           double b) noexcept {
#if defined(__CUDA_ARCH__)
  return __dadd_rn(a, b);
#else
  return a + b;
#endif
}

// Only arrival-side quantities. All fluxes are integrated population
// masses in physical volume units. The law supplies a separate impulse.
struct Collected {
  Point body{}, slip{};
  // The receiving sample can differ from the patch density used by the law.
  // Its state must remain valid even when centering cancels the whole lift.
  bool valid = false;
};
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE Collected
Collect(Site const& site, Bin const* bins, WallReturn::Arrival const* links,
        RoutedMassView arrivals, int cursor, Point const& n,
        PostCollisionCellValues const& local) noexcept {
  constexpr auto x = d3q19::cx, y = d3q19::cy, z = d3q19::cz;
  constexpr auto weights = d3q19::weight_numerators;
  auto const m = ComputeMoments(local.populations, x, y, z);
  Collected result{};
  if (!(m.rho > 0.) || !std::isfinite(m.rho) || !std::isfinite(m.ux) ||
      !std::isfinite(m.uy) || !std::isfinite(m.uz))
    return result;
  result.valid = true;
  Point const t = Tangent({m.ux, m.uy, m.uz}, n);
  Point flux{};
  double dm = 0.;
  for (int i = site.begin; i < site.end; ++i) {
    auto const bin = bins[i];
    int const q = bin.q;
    auto const c = Velocity(q);
    double a = 0.;
    for (; cursor < bin.end; ++cursor) {
      double const mass = arrivals[links[cursor].route];
      a += mass;
      // Keep the original path order for the body impulse, independent
      // of the per-direction sum, including across rank boundaries.
      for (int d = 0; d < 3; ++d)
        result.body[d] -= c[d] * (2. * mass);
    }
    double const b = weights[q] * bin.volume / d3q19::weight_denominator;
    double const eq =
        Equilibrium(b, -c[0], -c[1], -c[2], m.rho, t[0], t[1], t[2]);
    double const residual = a - eq;
    dm += residual;
    for (int d = 0; d < 3; ++d)
      flux[d] += c[d] * residual;
  }
  for (int d = 0; d < 3; ++d)
    flux[d] -= site.mean[d] * dm / site.sum;
  flux = Tangent(flux, n);
  for (int d = 0; d < 3; ++d) {
    double const response = -flux[d] / site.sum;
    result.slip[d] = AddRounded(m.rho * t[d], response);
  }
  return result;
}

// J adds a zero-mass, zero-impulse correction to the prescribed traction.
// Preserve the original summation order and audit the rounded increment.
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE bool
Reconstruct(Site const& site, Bin const* bins, Collected const& collected,
            double* out, double unit, WallReturn::IncidentError& error,
            Point const& base_impulse) noexcept {
  if (!collected.valid)
    return false;
  constexpr auto weights = d3q19::weight_numerators;
  auto const& slip = collected.slip;
  double mass = 0.;
  Point dp{};
  for (int i = site.begin; i < site.end; ++i) {
    auto const b = bins[i];
    double const w = double(weights[b.q]) / d3q19::weight_denominator;
    auto const c = Velocity(b.q);
    mass += w * b.volume * (6. * Dot(c, slip));
  }
  for (int i = site.begin; i < site.end; ++i) {
    auto const b = bins[i];
    auto const c = Velocity(b.q);
    double const w = double(weights[b.q]) / d3q19::weight_denominator;
    double const v = w * b.volume * (6. * Dot(c, slip)) -
                     mass * (weights[b.q] * b.volume / site.norm);
    for (int d = 0; d < 3; ++d)
      dp[d] += c[d] * v;
  }
  double net = 0., peak = 0.;
  Point p{};
  int i = site.begin;
  for (int q = 1; q < d3q19::ndir; ++q) {
    auto const c = Velocity(q);
    double delta = 0.;
    if (i < site.end && bins[i].q == q) {
      auto const b = bins[i++];
      double const w = double(weights[q]) / d3q19::weight_denominator;
      delta = w * b.volume * (6. * Dot(c, slip)) -
              mass * (weights[q] * b.volume / site.norm);
    }
    double const before = MinimumReturnMass(q, base_impulse);
    out[q - 1] = AddRounded(before, delta - MinimumReturnMass(q, dp));
    double const diff = out[q - 1] - before;
    peak = std::max(peak, std::abs(diff));
    net += diff;
    for (int d = 0; d < 3; ++d)
      p[d] += c[d] * diff;
  }
  if (!std::isfinite(net) || !std::isfinite(p[0]) || !std::isfinite(p[1]) ||
      !std::isfinite(p[2]))
    return false;
  error.mass = std::max(error.mass, std::abs(net) / unit);
  error.change = std::max(error.change, peak / unit);
  for (int d = 0; d < 3; ++d)
    error.momentum = std::max(error.momentum, std::abs(p[d]) / unit);
  return error.mass < 1.e-11 && error.momentum < 1.e-11;
}
} // namespace lbm3d::ibm::detail::incident
#endif
