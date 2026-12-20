#include <algorithm>
#include <CentroidFit.H>
#include <cuda_runtime.h>
#include <cstdio>
#include <cstdint>

__global__ void CheckFit(double* results, double const* weights) {
  double a[4 * 64]{};
  int offsets[48];
  std::uint16_t compact[48];
  int n = 0;
  for (int k = 0; k < 4; ++k)
    for (int j = 0; j < 4; ++j)
      for (int i = 1; i < 4; ++i) {
        double x = i + .5, y = j + .5, z = k + .5;
        int t = i + 4 * j + 16 * k;
        compact[n] = t;
        offsets[n++] = t;
        a[t] = 1 + .003 * (x + y - z);
        a[t + 64] = .01 * (x - 2 * y);
        a[t + 128] = .02 * (z + 3 * x);
        a[t + 192] = .03 * (x + y - z);
      }
  results[4] = lbm3d::ApplyCentroid<4>(results, a, 64, offsets, weights, 0, n);
  double other[4];
  if (lbm3d::ApplyCentroid<4>(other, a, 64, compact, weights, 0, n) != -1)
    results[4] = 0;
  for (int c = 0; c < 4; ++c)
    if (__double_as_longlong(other[c]) != __double_as_longlong(results[c]))
      results[4] = 0;
}
int main() {
  std::vector<lbm3d::FitPoint> points;
  std::vector<double> weights;
  for (int k = 0; k < 4; ++k)
    for (int j = 0; j < 4; ++j)
      for (int i = 1; i < 4; ++i)
        points.push_back({i + .5 - .9, j + .5 - 1.3, k + .5 - 2.1});
  if (!lbm3d::AffineWeights(points, weights))
    return 1;
  double* r = nullptr;
  if (cudaMallocManaged(&r, (5 + weights.size()) * sizeof(double)) !=
      cudaSuccess)
    return 2;
  std::copy(weights.begin(), weights.end(), r + 5);
  CheckFit<<<1, 1>>>(r, r + 5);
  if (cudaDeviceSynchronize() != cudaSuccess || r[4] != -1)
    return 3;
  double error =
      std::max({std::abs((r[0] - 1) / 3 - .0001), std::abs(r[1] + .017),
                std::abs(r[2] - .096), std::abs(r[3] - .003)});
  for (int i = 0; i < 4; ++i)
    if (!std::isfinite(r[i]))
      return 4;
  cudaFree(r);
  for (auto& p : points)
    p[0] = .25;
  if (lbm3d::AffineWeights(points, weights))
    return 5;
  std::printf("P4 affine pressure and velocity max error %.4g, rejected "
              "coplanar support\n",
              error);
  return error > 1.e-12;
}
