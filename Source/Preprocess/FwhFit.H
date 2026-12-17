#ifndef LBM3D_FWH_FIT_H_
#define LBM3D_FWH_FIT_H_
#include "FwhPreflight.H"
#include <AMReX_BoxIterator.H>

namespace lbm3d::preprocess::fwh {
// Weighted affine fit in coarse-cell units. A second orthogonalization
// pass avoids forming normal equations on asymmetric stencils.
inline FwhStencil Fit(Point const& target, int coarse, InitialGrid const& grid,
                      std::vector<amrex::BoxArray> const& covered) {
  using namespace amrex;
  FwhStencil result;
  result.mixed = true;
  double q[4][8]{}, r[4][4]{}, scale[8]{}, x[4][8]{};
  for (int l = coarse; l <= coarse + 1; ++l) {
    auto const& g = grid.Geom(l);
    auto center = g.Domain().smallEnd();
    for (int d = 0; d < 3; ++d)
      center[d] += int(std::floor((target[d] - g.ProbLo(d)) / g.CellSize(d)));
    struct Candidate {
      IntVect cell;
      Point delta;
      double distance;
    };
    std::vector<Candidate> candidates;
    for (BoxIterator it(grow(Box(center, center), 3)); it.ok(); ++it) {
      auto const cell = it();
      if (!grid.boxArray(l).contains(cell) ||
          (!covered[l].empty() && covered[l].contains(cell)))
        continue;
      Point delta{};
      double distance = 0;
      for (int d = 0; d < 3; ++d) {
        delta[d] = ((cell[d] - g.Domain().smallEnd(d) + .5) * g.CellSize(d) -
                    (target[d] - g.ProbLo(d))) /
                   grid.Geom(coarse).CellSize(d);
        distance += delta[d] * delta[d];
      }
      candidates.push_back({cell, delta, distance});
    }
    if (candidates.size() < 4)
      throw std::invalid_argument("insufficient WLS-8 support");
    std::partial_sort(candidates.begin(), candidates.begin() + 4,
                      candidates.end(), [](auto const& a, auto const& b) {
                        if (a.distance != b.distance)
                          return a.distance < b.distance;
                        for (int d = 0; d < 3; ++d)
                          if (a.cell[d] != b.cell[d])
                            return a.cell[d] < b.cell[d];
                        return false;
                      });
    for (int k = 0; k < 4; ++k) {
      auto const& c = candidates[k];
      int i = result.count++;
      result.sources[i] = {c.cell, 0., l};
      scale[i] = 1. / std::sqrt(c.distance);
      x[0][i] = 1;
      for (int d = 0; d < 3; ++d)
        x[d + 1][i] = c.delta[d];
      for (int j = 0; j < 4; ++j)
        q[j][i] = scale[i] * x[j][i];
    }
  }
  double inv[4][4]{}, norm = 0, inorm = 0;
  for (int j = 0; j < 4; ++j) {
    for (int pass = 0; pass < 2; ++pass)
      for (int k = 0; k < j; ++k) {
        double dot = 0;
        for (int i = 0; i < 8; ++i)
          dot += q[j][i] * q[k][i];
        r[k][j] += dot;
        for (int i = 0; i < 8; ++i)
          q[j][i] -= dot * q[k][i];
      }
    for (double u : q[j])
      r[j][j] += u * u;
    r[j][j] = std::sqrt(r[j][j]);
    if (!(r[j][j] > 1e-12))
      throw std::invalid_argument("rank deficient WLS-8");
    for (double& u : q[j])
      u /= r[j][j];
    for (int k = 0; k <= j; ++k) {
      double b = k == j;
      for (int a = k; a < j; ++a)
        b -= inv[k][a] * r[a][j];
      inv[k][j] = b / r[j][j];
      norm += r[k][j] * r[k][j];
      inorm += inv[k][j] * inv[k][j];
    }
  }
  result.condition = std::sqrt(norm * inorm);
  if (!std::isfinite(result.condition))
    throw std::invalid_argument("nonfinite WLS condition");
  for (int i = 0; i < 8; ++i)
    for (int j = 0; j < 4; ++j)
      result.sources[i].weight += q[j][i] * scale[i] * inv[0][j];
  for (int j = 0; j < 4; ++j) {
    double residual = -(j == 0);
    for (int i = 0; i < 8; ++i)
      residual += x[j][i] * result.sources[i].weight;
    if (!(std::abs(residual) < 1e-12))
      throw std::invalid_argument("WLS-8 moment failure");
  }
  int count = 0;
  for (auto const& src : result.sources)
    if (src.weight != 0.)
      result.sources[count++] = src;
  result.count = count;
  return result;
}
} // namespace lbm3d::preprocess::fwh
#endif
