#ifndef LBM3D_TESTS_IBM_REFLECTED_POPULATION_REFERENCE_H_
#define LBM3D_TESTS_IBM_REFLECTED_POPULATION_REFERENCE_H_

#include "PopulationGradientPlan.H"

#include <array>
#include <cstddef>
#include <functional>
#include <vector>

namespace lbm3d::test {

using preprocess::CellIndex;
using preprocess::FluidCellMoment;
using preprocess::Point3;
using preprocess::PopulationGradientStencil;
struct SourceVolumeMoment {
  double volume;
  Point3 first_moment;
};
struct PopulationTarget {
  CellIndex cell;
  int direction;

  bool operator<(PopulationTarget const& other) const noexcept {
    return cell < other.cell ||
           (cell == other.cell && direction < other.direction);
  }
};

struct PopulationTransportRoute {
  PopulationTarget target;
  SourceVolumeMoment moment;
  bool reflected;
};

struct PopulationTransportSource {
  CellIndex cell;
  int incoming_direction;
  SourceVolumeMoment fluid;
  std::size_t gradient_index;
  std::vector<PopulationTransportRoute> routes;
};

struct SourcePopulationResult {
  double limiter = 1.0;
  double source_mass = 0.0;
  std::vector<double> route_masses;
};

using PostCollisionPopulation =
    std::function<double(CellIndex const&, int direction)>;

// A single theta for all routes of this source/q prevents negative route mass
// when its postcollision cell average is nonnegative. Scaling all first-moment
// corrections together preserves the source's total population mass.
SourcePopulationResult
EvaluatePopulationSource(PopulationTransportSource const& source,
                         PopulationGradientStencil const& gradient,
                         PostCollisionPopulation const& postcollision);

} // namespace lbm3d::test
#endif
