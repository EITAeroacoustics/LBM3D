#ifndef LBM3D_IBM_PRESSURE_PLAN_H_
#define LBM3D_IBM_PRESSURE_PLAN_H_
#include "WallReturn.H"
#include <WallLaw.H>

namespace lbm3d::ibm::detail {
struct WallGradient {
  // Nonnegative indexes address the canonical postcollision gather.
  // Negative indexes address the compact density halo, encoded as -1-slot.
  int slot;
  WallReturn::Point coefficient;
};
struct PressureStress {
  double magnitude = 0., gradient = 0., beta = 0., blend = 0., root = 0.,
         reference = 0.;
};

AMREX_GPU_HOST_DEVICE inline double
PatchDensity(PostCollisionCellValues const& sample) {
  double rho = 0.;
  for (int q = 0; q < d3q19::ndir; ++q)
    rho += sample.populations[q];
  return rho;
}

// Solve in x=Ut/u_tau. The residual is strictly increasing.
AMREX_GPU_HOST_DEVICE inline double PgeStress(double speed, double re,
                                              double beta,
                                              WallLawParameters law,
                                              double& error) {
  auto residual = [=](double x) {
    return law.kappa * (x - law.intercept) + std::log(x / re) +
           std::log1p(beta * x * x);
  };
  if (!(re > 0 && std::isfinite(re) && beta >= 0 && std::isfinite(beta))) {
    error = 1.;
    return 0.;
  }
  // For x >= 1, log(x) and log1p(beta*x*x) are nonnegative. The tighter
  // upper bound keeps the bisection spacing from growing linearly with Re_y.
  double lo = 0.;
  double const bound = law.intercept + std::log(re) / law.kappa;
  double hi = std::min(std::max(re, law.intercept), std::max(1., bound));
  for (int i = 0; i < 52; ++i) {
    double const x = .5 * (lo + hi);
    if (residual(x) > 0.)
      hi = x;
    else
      lo = x;
  }
  double const x = .5 * (lo + hi);
  error = std::abs(residual(x));
  return (speed / x) * (speed / x);
}

AMREX_GPU_HOST_DEVICE inline PressureStress
EvaluatePge(WallReturn::Job const& ref, double const* velocity,
            PostCollisionCellValues const* samples, double const* halo,
            double nu, EbWallParameters parameters, WallGradient const* terms,
            int first, int end) {
  auto dot = [](auto const& a, auto const& b) {
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
  };
  auto const& n = ref.normal;
  double const vn = dot(velocity, n);
  WallReturn::Point t{};
  for (int d = 0; d < 3; ++d)
    t[d] = velocity[d] - vn * n[d];
  double const speed = std::sqrt(dot(t, t)),
               rho = PatchDensity(samples[ref.density]);
  PressureStress r{};
  auto const shear =
      SpaldingLaw::Solve(speed, ref.distance, nu, rho, parameters.inner);
  if (!shear.converged) {
    r.magnitude = -1.;
    return r;
  }
  if (speed == 0.)
    return r;
  for (auto& x : t)
    x /= speed;
  r.reference = shear.friction_speed;
  double const y = ref.distance, yp = y * r.reference / nu;
  double value = r.reference * r.reference;
  for (int k = first; k < end; ++k) {
    auto const& a = terms[k];
    double const neighbor =
        a.slot < 0 ? halo[-1 - a.slot] : PatchDensity(samples[a.slot]);
    if (!(neighbor > 0.) || !std::isfinite(neighbor)) {
      r.magnitude = -1.;
      return r;
    }
    r.gradient += dot(t, a.coefficient) * (neighbor - rho) / 3.;
  }
  if (yp > 5.) {
    r.beta = y * std::max(0., r.gradient) / (rho * speed * speed);
    double const s = yp >= 35. ? 1. : (yp - 5.) / 30.;
    r.blend = s * s * (3. - 2. * s);
    double const turbulent = PgeStress(speed, speed * y / nu, r.beta,
                                       parameters.logarithmic, r.root);
    value += r.blend * (turbulent - value);
  }
  r.magnitude = value > 0. && std::isfinite(r.gradient) && r.root < 1.e-10
                    ? rho * value
                    : -1.;
  return r;
}

// Evaluate once per distinct patch referenced on this rank. A patch shared
// across a seam has identical geometry, donors and ordered terms everywhere.
class PressurePlan {
public:
  struct Face {
    int job, begin, end;
  };
  using Cell = WallReturn::Cell;
  void Define(std::vector<WallReturn::Job>& jobs,
              std::vector<case_io::EbBlock> const& blocks,
              std::vector<SurfelBoxData> const& fluid,
              amrex::BoxArray const& boxes,
              amrex::DistributionMapping const& mapping, double h);
  void Bind(ReflectedSampleIndex const& samples,
            std::vector<WallReturn::Job> const& jobs);
  PressureStress const* Evaluate(WallReturn::Job const* jobs,
                                 PostCollisionCellValues const* samples,
                                 double const* velocities, double nu,
                                 EbWallParameters parameters);
  void AddStorage(ReflectedStorage& bytes) const;

private:
  std::vector<Cell> pending_send, neighbors;
  std::vector<WallGradient> pending_terms;
  std::vector<Face> pending_faces;
  lbm3d::detail::BoundaryPlan<int> pack;
  lbm3d::detail::BoundaryPlan<Face> faces;
  ReflectedExchange exchange;
  lbm3d::detail::ExchangeStaging<double> staging;
  amrex::Gpu::DeviceVector<WallGradient> terms;
  amrex::Gpu::DeviceVector<PressureStress> stress;
};
} // namespace lbm3d::ibm::detail
#endif
