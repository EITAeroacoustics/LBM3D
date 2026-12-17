#pragma once
#include <cstddef>
#include <complex>
#include <cstdint>
#include <vector>
namespace eit {
enum class Scheme { Central2, Central4 };
struct Stencil {
  int before, after;
  double weights[5]; // newest sample first
};
constexpr Stencil Difference(Scheme scheme) {
  if (scheme == Scheme::Central2)
    return {1, 1, {.5, 0., -.5}};
  return {2, 2, {-1. / 12., 2. / 3., 0., -2. / 3., 1. / 12.}};
}
// After sample validation, reuse the four FP64 slots for mass and force.
// Both kernels consume these sources. A zero-frame Block only inspects rays.
void PrepareSources(std::size_t panels, std::size_t frames, double density,
                    double const* stream, double const* geometry,
                    double* values);
void Spectrum(std::size_t panels, std::size_t frames, std::size_t offset,
              std::size_t total, double dt, double sound, double const* stream,
              double const* observer, double const* geometry,
              double const* samples, std::vector<std::int64_t> const& bins,
              double* result, std::complex<double>* phases, bool initialize);
int Block(std::size_t panels, std::size_t frames, std::size_t offset,
          std::size_t total, double dt, double sound, double const* stream,
          double const* observer, double const* geometry, double const* samples,
          double* bounds, double* result, Scheme scheme);
} // namespace eit
