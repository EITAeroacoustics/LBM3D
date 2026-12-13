#include "ReflectedPopulationReference.H"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>

namespace lbm3d::test {
namespace {

using preprocess::PopulationGradientNeighbor;
double CheckedPostCollision(PostCollisionPopulation const& postcollision,
                            CellIndex const& cell, int direction) {
  double const value = postcollision(cell, direction);
  if (!std::isfinite(value) || value < 0.0) {
    throw std::runtime_error(
        "Reflected transport needs nonnegative postcollision populations.");
  }
  return value;
}

} // namespace

SourcePopulationResult
EvaluatePopulationSource(PopulationTransportSource const& source,
                         PopulationGradientStencil const& gradient,
                         PostCollisionPopulation const& postcollision) {
  if (!postcollision || gradient.source_cell != source.cell) {
    throw std::invalid_argument("Invalid reflected population source sample.");
  }
  double const mean = CheckedPostCollision(postcollision, source.cell,
                                           source.incoming_direction);
  Point3 slope{};
  for (int d = 0; d < 3; ++d) {
    slope[d] = gradient.source_coefficient[d] * mean;
  }
  for (PopulationGradientNeighbor const& neighbor : gradient.neighbors) {
    double const value = CheckedPostCollision(postcollision, neighbor.cell,
                                              source.incoming_direction);
    for (int d = 0; d < 3; ++d) {
      slope[d] += neighbor.coefficient[d] * value;
    }
  }
  Point3 centroid{};
  for (int d = 0; d < 3; ++d) {
    centroid[d] = source.fluid.first_moment[d] / source.fluid.volume;
  }
  std::vector<double> corrections;
  corrections.reserve(source.routes.size());
  double limiter = 1.0;
  for (PopulationTransportRoute const& route : source.routes) {
    double correction = 0.0;
    for (int d = 0; d < 3; ++d) {
      correction += slope[d] * (route.moment.first_moment[d] -
                                route.moment.volume * centroid[d]);
    }
    corrections.push_back(correction);
    if (correction < 0.0) {
      limiter = std::min(limiter, route.moment.volume * mean / -correction);
    }
  }
  if (limiter < 1.0 && limiter > 0.0) {
    limiter = std::nextafter(limiter, 0.0);
  }
  SourcePopulationResult result;
  result.limiter = limiter;
  result.source_mass = source.fluid.volume * mean;
  result.route_masses.reserve(source.routes.size());
  double routed = 0.0;
  for (std::size_t index = 0; index < source.routes.size(); ++index) {
    double const mass = source.routes[index].moment.volume * mean +
                        limiter * corrections[index];
    if (!std::isfinite(mass) || mass < 0.0) {
      throw std::runtime_error("Negative reflected route mass.");
    }
    result.route_masses.push_back(mass);
    routed += mass;
  }
  double const mass_tolerance = 64.0 * std::numeric_limits<double>::epsilon() *
                                (source.routes.size() + 1) * result.source_mass;
  if (std::abs(routed - result.source_mass) > mass_tolerance) {
    throw std::runtime_error(
        "Reflected source population mass does not close.");
  }
  return result;
}

} // namespace lbm3d::test
