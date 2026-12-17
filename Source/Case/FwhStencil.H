#ifndef LBM3D_FWH_STENCIL_H_
#define LBM3D_FWH_STENCIL_H_
#include <AMReX_Geometry.H>
#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <stdexcept>
namespace lbm3d {
struct FwhStencil {
  struct Source {
    amrex::IntVect cell;
    double weight;
    int level = 0;
  };
  std::array<Source, 8> sources;
  int count = 0;
  bool mixed = false;
  double condition = 1.;
};

// Coordinates are relative to flow cell centers, even for half-cell cuts.
// Remove only rounding noise at an integer. Never repair a missing source.
inline FwhStencil MakeFwhStencil(std::array<double, 3> const& point,
                                 amrex::Geometry const& geometry) {
  using namespace amrex;
  IntVect base;
  std::array<double, 3> fraction{}, target{}, tolerance{}, moment{};
  for (int d = 0; d < 3; ++d) {
    double const h = geometry.CellSize(d);
    double const r = (point[d] - geometry.ProbLo(d)) / h - .5;
    if (!std::isfinite(r) || r < -1. || r > geometry.Domain().length(d))
      throw std::invalid_argument("invalid FW-H interpolation point");
    tolerance[d] = 16 * std::numeric_limits<double>::epsilon() *
                   std::max({1., std::abs(r), std::abs(point[d] / h)});
    if (tolerance[d] >= .125)
      throw std::invalid_argument(
          "insufficient coordinate precision for FW-H interpolation");
    target[d] = r;
    double const x =
        std::abs(r - std::round(r)) <= tolerance[d] ? std::round(r) : r;
    base[d] = static_cast<int>(std::floor(x));
    fraction[d] = x - base[d];
  }
  FwhStencil result;
  double sum = 0;
  for (int mask = 0; mask < 8; ++mask) {
    double weight = 1.;
    auto cell = base;
    for (int d = 0; d < 3; ++d) {
      int const upper = (mask >> d) & 1;
      weight *= upper ? fraction[d] : 1. - fraction[d];
      cell[d] += upper;
    }
    if (weight == 0.)
      continue;
    if (!(weight > 0.))
      throw std::invalid_argument("invalid FW-H interpolation weight");
    sum += weight;
    for (int d = 0; d < 3; ++d)
      moment[d] += weight * (cell[d] - target[d]);
    result.sources[result.count++] = {cell + geometry.Domain().smallEnd(),
                                      weight};
  }
  for (int d = 0; d < 3; ++d)
    if (std::abs(sum - 1.) > 2.e-15 || std::abs(moment[d]) > 2 * tolerance[d])
      throw std::invalid_argument("invalid FW-H interpolation moments");
  return result;
}
} // namespace lbm3d
#endif
