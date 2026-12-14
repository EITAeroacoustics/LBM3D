#include "Spalding.H"
#include <AMReX.H>
#include <AMReX_GpuContainers.H>
#include <AMReX_GpuLaunch.H>
#include <AMReX_Print.H>

#include <cmath>
#include <limits>

namespace {
using amrex::Real;

struct Sample {
  Real speed, distance, nu, rho;
};

// Independent bisection in friction velocity. Evaluate y+ with a positive
// series to avoid subtracting nearly equal terms in the viscous sublayer.
Real Reference(Sample sample) {
  Real lower = 0;
  Real upper =
      sample.speed + std::sqrt(sample.nu * sample.speed / sample.distance);
  for (int iteration = 0; iteration < 100; ++iteration) {
    Real const friction = (lower + upper) / 2;
    Real const velocity = sample.speed / friction;
    Real const x = 0.4 * velocity;
    Real term = 1, tail = 0;
    for (int order = 1; order <= 240; ++order) {
      term *= x / order;
      if (order >= 4)
        tail += term;
    }
    if (velocity + std::exp(-2.2) * tail >
        sample.distance * friction / sample.nu)
      lower = friction;
    else
      upper = friction;
  }
  return 0.5 * (lower + upper);
}

void Check() {
  amrex::Vector<Sample> samples{{0, 1, 1, 1}};
  for (int exponent = -12; exponent <= 12; ++exponent) {
    for (Real speed : {0.0001, 0.04, 0.12}) {
      Real const nu = 1.e-5;
      samples.push_back(
          {speed, std::pow(10., exponent) * nu / speed, nu, 1.07});
    }
  }
  // Resolve the seeding transition and the small-x series switch.
  for (int index = -1200; index <= 1200; ++index)
    samples.push_back({0.06, std::pow(10., index / 100.), 0.06, 1.02});
  for (Real reynolds : {99.999999, 100., 100.000001, 1.5625, 1.563})
    samples.push_back({1., reynolds, 1., 1.});
  int const valid_count = static_cast<int>(samples.size());
  Real const inf = std::numeric_limits<Real>::infinity();
  Real const nan = std::numeric_limits<Real>::quiet_NaN();
  samples.insert(samples.end(), {{-1, 1, 1, 1},
                                 {0, 0, 1, 1},
                                 {1, 1, 0, 1},
                                 {1, 1, 1, -1},
                                 {nan, 1, 1, 1},
                                 {0, inf, 1, 1},
                                 {1, 1, inf, 1},
                                 {1, 1, 1, nan}});
  int const count = static_cast<int>(samples.size());
  amrex::Gpu::DeviceVector<Sample> input(count);
  amrex::Gpu::DeviceVector<lbm3d::WallShear> output(count);
  amrex::Gpu::copy(amrex::Gpu::hostToDevice, samples.begin(), samples.end(),
                   input.begin());
  auto const* data = input.data();
  auto* shear = output.data();
  amrex::ParallelFor(count, [=] AMREX_GPU_DEVICE(int i) noexcept {
    auto const sample = data[i];
    shear[i] = lbm3d::SpaldingLaw::Solve(sample.speed, sample.distance,
                                         sample.nu, sample.rho);
  });
  amrex::Vector<lbm3d::WallShear> results(count);
  amrex::Gpu::copy(amrex::Gpu::deviceToHost, output.begin(), output.end(),
                   results.begin());
  Real maximum_error = 0;
  for (int i = 0; i < count; ++i) {
    auto const result = results[i];
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(result.converged == (i < valid_count),
                                     "Unexpected Spalding solve status.");
    if (i >= valid_count)
      continue;
    if (i == 0) {
      AMREX_ALWAYS_ASSERT(result.friction_speed == 0 &&
                          result.stress_magnitude == 0);
      continue;
    }
    Real const reference = Reference(samples[i]);
    Real const error = std::abs(result.friction_speed / reference - 1);
    maximum_error = std::max(maximum_error, error);
    AMREX_ALWAYS_ASSERT(error <= 1.e-10);
    AMREX_ALWAYS_ASSERT(std::abs(result.stress_magnitude /
                                     (samples[i].rho * reference * reference) -
                                 1) <= 3.e-10);
  }
  amrex::Print() << "SPALDING samples=" << count
                 << " max_relative_error=" << maximum_error << "\n";
}
} // namespace

int main(int argc, char** argv) {
  amrex::Initialize(argc, argv);
  Check();
  amrex::Finalize();
}
