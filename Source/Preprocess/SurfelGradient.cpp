#include "SurfelGradient.H"

#include <algorithm>
#include <cmath>
#include <utility>

namespace lbm3d::preprocess {

std::vector<double>
NormalGradientWeights(Point3 const& surfel_point, Point3 const& normal,
                      std::vector<GradientSample> const& samples) {
  double system[3][4]{};
  for (GradientSample const& sample : samples) {
    Point3 delta{};
    for (int d = 0; d < 3; ++d) {
      delta[d] = sample.fluid_centroid[d] - surfel_point[d];
      for (int e = 0; e < 3; ++e) {
        system[d][e] += sample.fluid_volume * delta[d] *
                        (sample.fluid_centroid[e] - surfel_point[e]);
      }
    }
  }
  double scale = 0.0;
  for (int d = 0; d < 3; ++d) {
    scale = std::max(scale, system[d][d]);
    system[d][3] = normal[d];
  }
  if (scale == 0.0) {
    return {};
  }

  for (int column = 0; column < 3; ++column) {
    int pivot = column;
    for (int row = column + 1; row < 3; ++row) {
      if (std::abs(system[row][column]) > std::abs(system[pivot][column])) {
        pivot = row;
      }
    }
    if (std::abs(system[pivot][column]) <= 1.0e-12 * scale) {
      return {};
    }
    for (int entry = column; entry < 4; ++entry) {
      std::swap(system[column][entry], system[pivot][entry]);
    }
    double const inverse_pivot = 1.0 / system[column][column];
    for (int entry = column; entry < 4; ++entry) {
      system[column][entry] *= inverse_pivot;
    }
    for (int row = 0; row < 3; ++row) {
      if (row == column) {
        continue;
      }
      double const factor = system[row][column];
      for (int entry = column; entry < 4; ++entry) {
        system[row][entry] -= factor * system[column][entry];
      }
    }
  }

  std::vector<double> weights;
  weights.reserve(samples.size());
  for (GradientSample const& sample : samples) {
    double coefficient = 0.0;
    for (int d = 0; d < 3; ++d) {
      coefficient +=
          system[d][3] * (sample.fluid_centroid[d] - surfel_point[d]);
    }
    weights.push_back(sample.fluid_volume * coefficient);
  }
  return weights;
}

} // namespace lbm3d::preprocess
