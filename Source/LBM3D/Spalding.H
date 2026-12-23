#ifndef LBM3D_SPALDING_H_
#define LBM3D_SPALDING_H_

#include <PhysicsParameters.H>
#include <AMReX_GpuQualifiers.H>
#include <AMReX_REAL.H>
#include <cmath>

namespace lbm3d {

struct WallShear {
  amrex::Real friction_speed = 0;
  amrex::Real stress_magnitude = 0;
  bool converged = false;
};

struct SpaldingLaw {
  using Real = amrex::Real;

  // Solve u+ y+(u+) = Re_y. The caller supplies the magnitude of the
  // tangential relative velocity and must handle failure at the sample.
  AMREX_GPU_HOST_DEVICE static WallShear
  Solve(Real speed, Real distance, Real nu, Real rho,
        WallLawParameters law = {}) noexcept {
    if (!(speed >= 0 && distance > 0 && nu > 0 && rho > 0) ||
        !std::isfinite(speed) || !std::isfinite(distance) ||
        !std::isfinite(nu) || !std::isfinite(rho))
      return {};
    if (speed == 0)
      return {0, 0, true};
    Real const reynolds = speed * distance / nu;
    if (!(reynolds > 0 && std::isfinite(reynolds)))
      return {};

    // Keep the original bracket for the reference law. For other laws
    // the viscous solution bounds u+ because the exponential tail is positive.
    Real lower = 0;
    Real const viscous = std::sqrt(reynolds);
    bool const reference = law.kappa == 0.4 && law.intercept == 5.5;
    Real upper = reference && viscous > 1800 ? 1800 : viscous;
    Real velocity = upper;
    if (reynolds > 100) {
      Real const estimate = reference ? 2.5 * std::log(0.55 * reynolds)
                                      : std::log(reynolds) / law.kappa;
      if (estimate < upper)
        velocity = estimate;
    }
    Real const factor = std::exp(-law.kappa * law.intercept);
    constexpr Real tolerance = 1.e-12;
    for (int iteration = 0; iteration < 96; ++iteration) {
      auto const result = Evaluate(velocity, law, factor);
      Real const residual = result.value - reynolds;
      if (residual > 0)
        upper = velocity;
      else
        lower = velocity;
      // F(u) = u Y(u), Y increasing. The root lies between u and
      // u Re/F(u), so |F-Re| / F bounds relative bracket width even
      // when Newton has approached the root from only one side.
      if (std::abs(residual) <= tolerance * reynolds &&
          std::abs(residual) <= tolerance * result.value) {
        Real const friction = speed / velocity;
        Real const stress = rho * friction * friction;
        if (stress > 0 && std::isfinite(stress))
          return {friction, stress, true};
        return {};
      }
      // Safeguard Newton even when a large exponential overflows.
      Real const midpoint = 0.5 * (lower + upper);
      Real next = midpoint;
      if (iteration < 32 && result.derivative > 0 &&
          std::isfinite(result.derivative)) {
        Real const candidate = velocity - residual / result.derivative;
        if (candidate > lower && candidate < upper)
          next = candidate;
      }
      velocity = next;
    }
    return {};
  }

private:
  struct Product {
    Real value, derivative;
  };

  AMREX_GPU_HOST_DEVICE static Product
  Evaluate(Real velocity, WallLawParameters law, Real factor) noexcept {
    auto const [kappa, intercept] = law;
    Real const x = kappa * velocity;
    // Evaluate the scaled exponential directly beyond exp(x)'s range.
    // A large positive intercept can keep the product representable.
    if (x > 709) {
      Real const scaled = std::exp(x - kappa * intercept);
      Real const distance = velocity + scaled;
      return {velocity * distance, distance + velocity * (1 + kappa * scaled)};
    }
    Real const cubic = x * x * x / 6;
    Real tail;
    if (x < 0.5) {
      Real term = cubic * x / 4;
      tail = term;
      for (int order = 5; order <= 16; ++order) {
        term *= x / order;
        tail += term;
      }
    } else {
      tail = (std::exp(x) - 1) - x - x * x / 2 - cubic;
    }
    Real const distance = velocity + factor * tail;
    Real const slope = 1 + kappa * factor * (tail + cubic);
    return {velocity * distance, distance + velocity * slope};
  }
};

} // namespace lbm3d
#endif
