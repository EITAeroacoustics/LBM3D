#ifndef LBM3D_CENTROID_FIT_H_
#define LBM3D_CENTROID_FIT_H_
#include <AMReX_GpuQualifiers.H>
#include <AMReX_Math.H>
#include <array>
#include <cmath>
#include <limits>
#include <vector>

namespace lbm3d {
using FitPoint = std::array<double, 3>;

// For A=[1,dx,dy,dz] in cell units, factor sqrt(W) A = Q R.
// Reorthogonalize the four columns. The first fitted coefficient is
// (sqrt(W) Q R^-T e0)^T f. No normal equations or time-dependent pivoting.
inline bool AffineWeights(std::vector<FitPoint> const& points,
                          std::vector<double>& weights) {
  using Row = std::array<double, 4>;
  if (points.size() < 4)
    return false;
  std::vector<Row> q(points.size());
  weights.resize(points.size());
  for (size_t i = 0; i < points.size(); ++i) {
    auto [x, y, z] = points[i];
    double s = 1 / std::sqrt(1 + x * x + y * y + z * z);
    weights[i] = s;
    q[i] = {s, s * x, s * y, s * z};
  }
  double r[4][4]{};
  Row rhs{1, 0, 0, 0};
  for (int j = 0; j < 4; ++j) {
    for (int pass = 0; pass < 2; ++pass) {
      for (int k = 0; k < j; ++k) {
        double a = 0;
        for (auto const& row : q)
          a += row[k] * row[j];
        r[k][j] += a;
        for (auto& row : q)
          row[j] -= a * row[k];
      }
    }
    double sq = 0;
    for (auto const& row : q)
      sq += row[j] * row[j];
    r[j][j] = std::sqrt(sq);
    if (!(r[j][j] >
          std::sqrt(std::numeric_limits<double>::epsilon()) * r[0][0]))
      return false;
    for (auto& row : q)
      row[j] /= r[j][j];
    for (int k = 0; k < j; ++k)
      rhs[j] -= r[k][j] * rhs[k];
    rhs[j] /= r[j][j];
  }
  Row residual{-1, 0, 0, 0};
  for (size_t i = 0; i < points.size(); ++i) {
    double a = 0;
    for (int j = 0; j < 4; ++j)
      a += q[i][j] * rhs[j];
    weights[i] *= a;
    residual[0] += weights[i];
    for (int d = 0; d < 3; ++d)
      residual[d + 1] += weights[i] * points[i][d];
  }
  for (double x : residual)
    if (!(std::abs(x) <= 1.e-12))
      return false;
  return true;
}

// A missing sample is never silently dropped or substituted after planning.
template <int N>
AMREX_GPU_DEVICE inline int ApplyCentroid(double* out, double const* field,
                                          long long stride, int const* offsets,
                                          double const* weights, size_t begin,
                                          size_t end) noexcept {
  // Accumulate locally in support order. The output may be global device
  // memory and must not be reread on every support.
  double sum[N]{};
  for (auto j = begin; j < end; ++j) {
    for (int c = 0; c < N; ++c) {
      double v = field[offsets[j] + stride * c];
      if (!amrex::Math::isfinite(v) || (c == 0 && v <= 0))
        return offsets[j];
      sum[c] += weights[j] * v;
    }
  }
  for (int c = 0; c < N; ++c)
    out[c] = sum[c];
  return -1;
}
} // namespace lbm3d
#endif
