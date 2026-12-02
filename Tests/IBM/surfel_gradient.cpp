#include "SurfelGradient.H"

#include <cassert>
#include <cmath>
#include <vector>

using lbm3d::preprocess::ConvexSolidVoxelMoment;
using lbm3d::preprocess::GradientSample;
using lbm3d::preprocess::NormalGradientWeights;
using lbm3d::preprocess::Point3;
using lbm3d::preprocess::Triangle;
using lbm3d::preprocess::VoxelBox;

namespace {

bool Near(double actual, double expected) {
  return std::abs(actual - expected) < 1.0e-12;
}

double Apply(std::vector<double> const& weights,
             std::vector<GradientSample> const& samples, Point3 const& row) {
  double derivative = 0.0;
  for (std::size_t i = 0; i < weights.size(); ++i) {
    Point3 const& position = samples[i].fluid_centroid;
    double const velocity =
        row[0] * position[0] + row[1] * position[1] + row[2] * position[2];
    derivative += weights[i] * velocity;
  }
  return derivative;
}

} // namespace

int main() {
  std::vector<GradientSample> const samples{{{1.0, 0.0, 0.0}, 1.0},
                                            {{1.0, 1.0, 0.0}, 2.0},
                                            {{1.0, 0.0, 1.0}, 3.0},
                                            {{2.0, 0.0, 0.0}, 4.0}};
  Point3 const wall_point{0.0, 0.0, 0.0};

  auto const axial =
      NormalGradientWeights(wall_point, {1.0, 0.0, 0.0}, samples);
  assert(axial.size() == samples.size());
  assert(Near(Apply(axial, samples, {2.0, 3.0, 4.0}), 2.0));
  assert(Near(Apply(axial, samples, {5.0, -2.0, 1.0}), 5.0));
  assert(Near(Apply(axial, samples, {-1.0, 1.0, 0.0}), -1.0));

  double const diagonal = 1.0 / std::sqrt(3.0);
  auto const oblique = NormalGradientWeights(
      wall_point, {diagonal, diagonal, diagonal}, samples);
  assert(oblique.size() == samples.size());
  assert(Near(Apply(oblique, samples, {2.0, 3.0, 4.0}), 9.0 * diagonal));
  assert(Near(Apply(oblique, samples, {5.0, -2.0, 1.0}), 4.0 * diagonal));
  assert(Near(Apply(oblique, samples, {-1.0, 1.0, 0.0}), 0.0));

  std::vector<GradientSample> shifted = samples;
  for (auto& sample : shifted) {
    sample.fluid_centroid[0] += 10.0;
    sample.fluid_centroid[1] += 20.0;
    sample.fluid_centroid[2] += 30.0;
  }
  auto const translated =
      NormalGradientWeights({10.0, 20.0, 30.0}, {1.0, 0.0, 0.0}, shifted);
  for (std::size_t i = 0; i < axial.size(); ++i) {
    assert(Near(translated[i], axial[i]));
  }

  std::vector<GradientSample> const line{{{1.0, 0.0, 0.0}, 1.0},
                                         {{2.0, 0.0, 0.0}, 1.0}};
  assert(NormalGradientWeights(wall_point, {1.0, 0.0, 0.0}, line).empty());

  Point3 const origin{0.0, 0.0, 0.0};
  Point3 const x{1.0, 0.0, 0.0};
  Point3 const y{0.0, 1.0, 0.0};
  Point3 const z{0.0, 0.0, 1.0};
  std::vector<Triangle> const tetrahedron{
      {{x, y, z}}, {{origin, y, x}}, {{origin, x, z}}, {{origin, z, y}}};
  auto const solid = ConvexSolidVoxelMoment(
      tetrahedron, VoxelBox{{0.0, 0.0, 0.0}, {1.0, 1.0, 1.0}});
  double const fluid_volume = 1.0 - solid.volume;
  Point3 fluid_centroid{};
  for (int d = 0; d < 3; ++d) {
    fluid_centroid[d] = (0.5 - solid.volume * solid.centroid[d]) / fluid_volume;
  }
  std::vector<GradientSample> const cut_samples{{fluid_centroid, fluid_volume},
                                                {{1.5, 0.5, 0.5}, 1.0},
                                                {{0.5, 1.5, 0.5}, 1.0},
                                                {{0.5, 0.5, 1.5}, 1.0}};
  Point3 const facet_point{1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0};
  auto const cut_weights = NormalGradientWeights(
      facet_point, {diagonal, diagonal, diagonal}, cut_samples);
  assert(cut_weights.size() == cut_samples.size());
  double derivative = 0.0;
  for (std::size_t i = 0; i < cut_samples.size(); ++i) {
    Point3 const& position = cut_samples[i].fluid_centroid;
    double const velocity = 2.0 * (position[0] - facet_point[0]) -
                            3.0 * (position[1] - facet_point[1]) +
                            4.0 * (position[2] - facet_point[2]);
    derivative += cut_weights[i] * velocity;
  }
  assert(Near(derivative, 3.0 * diagonal));
}
