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
using preprocess::ReflectedSourcePlan;
using preprocess::SourceVolumeMoment;
using preprocess::ValidGridCell;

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

struct ReflectedPopulationPlan {
  Point3 cell_size;
  std::vector<PopulationGradientStencil> gradients;
  std::vector<PopulationTransportSource> sources;
};

struct SourcePopulationResult {
  double limiter = 1.0;
  double source_mass = 0.0;
  std::vector<double> route_masses;
};

struct TargetPopulationResult {
  PopulationTarget target;
  double fluid_volume;
  double population;
};

struct ReflectedPopulationStepResult {
  std::vector<TargetPopulationResult> targets;
  std::vector<double> source_limiters;
  // Fluid impulse on the fixed body, before division by the time step.
  Point3 body_impulse{};
};

using PostCollisionPopulation =
    std::function<double(CellIndex const&, int direction)>;

// Merge all facets that share a source, direction, target and output
// direction. The same gradient stencil is used by every q at a source cell.
// The caller first merges cross-box Surfel fragments for each source/q.
ReflectedPopulationPlan
BuildReflectedPopulationPlan(std::vector<ReflectedSourcePlan> sources,
                             std::vector<PopulationGradientStencil> gradients,
                             Point3 const& cell_size);

// A single theta for all routes of this source/q prevents negative route mass
// when its postcollision cell average is nonnegative. Scaling all first-moment
// corrections together preserves the source's total population mass.
SourcePopulationResult
EvaluatePopulationSource(PopulationTransportSource const& source,
                         PopulationGradientStencil const& gradient,
                         PostCollisionPopulation const& postcollision);

// Only boundary-affected target populations are returned. An unaffected
// direct predecessor is included when a reflected route reaches its target.
// This CPU contract assumes every target and predecessor lies on this level;
// open boundaries and coarse/fine interfaces are checked by the caller.
ReflectedPopulationStepResult
EvaluateReflectedPopulationStep(ReflectedPopulationPlan const& plan,
                                PostCollisionPopulation const& postcollision,
                                FluidCellMoment const& fluid_moment,
                                ValidGridCell const& valid_cell);

} // namespace lbm3d::test

#endif
