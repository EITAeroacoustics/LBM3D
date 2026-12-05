#include "ReflectedPopulationReference.H"

#include <D3Q19.H>

#include <algorithm>
#include <cmath>
#include <limits>
#include <map>
#include <set>
#include <stdexcept>
#include <tuple>
#include <utility>

namespace lbm3d::test {
namespace {

using preprocess::PopulationGradientNeighbor;
using preprocess::ReflectedTargetRoute;

using SourceKey = std::pair<CellIndex, int>;

double CellVolume(Point3 const& cell_size) {
  double volume = 1.0;
  for (double const width : cell_size) {
    if (!std::isfinite(width) || width <= 0.0) {
      throw std::invalid_argument(
          "Reflected transport needs positive cell widths.");
    }
    volume *= width;
  }
  return volume;
}

double CheckedPostCollision(PostCollisionPopulation const& postcollision,
                            CellIndex const& cell, int direction) {
  double const value = postcollision(cell, direction);
  if (!std::isfinite(value) || value < 0.0) {
    throw std::runtime_error(
        "Reflected transport needs nonnegative postcollision populations.");
  }
  return value;
}

void Add(SourceVolumeMoment& total, SourceVolumeMoment const& part) {
  total.volume += part.volume;
  for (int d = 0; d < 3; ++d) {
    total.first_moment[d] += part.first_moment[d];
  }
}

void CheckSourcePartition(PopulationTransportSource const& source,
                          Point3 const& cell_size) {
  SourceVolumeMoment sum;
  for (PopulationTransportRoute const& route : source.routes) {
    if (!std::isfinite(route.moment.volume) || route.moment.volume < 0.0) {
      throw std::invalid_argument("Invalid reflected transport route volume.");
    }
    Add(sum, route.moment);
  }
  double const volume_tolerance =
      64.0 * std::numeric_limits<double>::epsilon() *
      (source.routes.size() + 1) * std::max(sum.volume, source.fluid.volume);
  if (!std::isfinite(source.fluid.volume) || source.fluid.volume <= 0.0 ||
      std::abs(sum.volume - source.fluid.volume) > volume_tolerance) {
    throw std::invalid_argument("Reflected source volume does not close.");
  }
  for (int d = 0; d < 3; ++d) {
    if (!std::isfinite(source.fluid.first_moment[d]) ||
        std::abs(sum.first_moment[d] - source.fluid.first_moment[d]) >
            volume_tolerance * cell_size[d]) {
      throw std::invalid_argument("Reflected source moment does not close.");
    }
  }
}

} // namespace

ReflectedPopulationPlan
BuildReflectedPopulationPlan(std::vector<ReflectedSourcePlan> sources,
                             std::vector<PopulationGradientStencil> gradients,
                             Point3 const& cell_size) {
  (void)CellVolume(cell_size);
  std::sort(gradients.begin(), gradients.end(),
            [](auto const& left, auto const& right) {
              return left.source_cell < right.source_cell;
            });
  std::map<CellIndex, std::size_t> gradient_indices;
  for (std::size_t index = 0; index < gradients.size(); ++index) {
    if (!gradient_indices.emplace(gradients[index].source_cell, index).second) {
      throw std::invalid_argument("Duplicate reflected gradient source.");
    }
  }
  std::sort(sources.begin(), sources.end(),
            [](auto const& left, auto const& right) {
              return std::tie(left.source_cell, left.incoming_direction) <
                     std::tie(right.source_cell, right.incoming_direction);
            });
  ReflectedPopulationPlan plan{cell_size, std::move(gradients), {}};
  plan.sources.reserve(sources.size());
  std::set<CellIndex> used_gradients;
  for (ReflectedSourcePlan& source : sources) {
    if (!plan.sources.empty() &&
        plan.sources.back().cell == source.source_cell &&
        plan.sources.back().incoming_direction == source.incoming_direction) {
      throw std::invalid_argument("Duplicate reflected population source.");
    }
    if (source.incoming_direction <= 0 ||
        source.incoming_direction >= d3q19::ndir) {
      throw std::invalid_argument("Invalid reflected incoming direction.");
    }
    auto const gradient = gradient_indices.find(source.source_cell);
    if (gradient == gradient_indices.end()) {
      throw std::invalid_argument("Reflected source has no gradient stencil.");
    }
    used_gradients.insert(source.source_cell);
    PopulationTransportSource result{source.source_cell,
                                     source.incoming_direction,
                                     source.fluid,
                                     gradient->second,
                                     {}};
    std::map<PopulationTarget, PopulationTransportRoute> merged;
    if (source.direct.volume > 0.0) {
      PopulationTarget const target{source.direct_target_cell,
                                    source.incoming_direction};
      merged.emplace(target,
                     PopulationTransportRoute{target, source.direct, false});
    }
    std::sort(source.reflected.begin(), source.reflected.end(),
              [](auto const& left, auto const& right) {
                return std::tie(left.triangle_id, left.surfel_cell,
                                left.target_cell) < std::tie(right.triangle_id,
                                                             right.surfel_cell,
                                                             right.target_cell);
              });
    for (ReflectedTargetRoute const& route : source.reflected) {
      if (route.source_moment.volume <= 0.0) {
        throw std::invalid_argument("Empty reflected population route.");
      }
      PopulationTarget const target{route.target_cell,
                                    d3q19::opposite[source.incoming_direction]};
      auto [entry, inserted] = merged.try_emplace(
          target, PopulationTransportRoute{target, {}, true});
      (void)inserted;
      Add(entry->second.moment, route.source_moment);
    }
    result.routes.reserve(merged.size());
    for (auto const& [key, route] : merged) {
      (void)key;
      result.routes.push_back(route);
    }
    CheckSourcePartition(result, cell_size);
    plan.sources.push_back(std::move(result));
  }
  if (used_gradients.size() != plan.gradients.size()) {
    throw std::invalid_argument("Unused reflected population gradient.");
  }
  return plan;
}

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

ReflectedPopulationStepResult
EvaluateReflectedPopulationStep(ReflectedPopulationPlan const& plan,
                                PostCollisionPopulation const& postcollision,
                                FluidCellMoment const& fluid_moment,
                                ValidGridCell const& valid_cell) {
  if (!postcollision || !fluid_moment || !valid_cell) {
    throw std::invalid_argument(
        "Reflected step needs population and grid data.");
  }
  struct TargetMass {
    double mass = 0.0;
    double volume = 0.0;
  };
  std::map<PopulationTarget, TargetMass> target_masses;
  std::set<SourceKey> affected;
  double const cell_volume = CellVolume(plan.cell_size);
  ReflectedPopulationStepResult result;
  result.source_limiters.reserve(plan.sources.size());
  for (PopulationTransportSource const& source : plan.sources) {
    affected.emplace(source.cell, source.incoming_direction);
    SourcePopulationResult const values = EvaluatePopulationSource(
        source, plan.gradients[source.gradient_index], postcollision);
    result.source_limiters.push_back(values.limiter);
    for (std::size_t index = 0; index < source.routes.size(); ++index) {
      PopulationTransportRoute const& route = source.routes[index];
      auto& target = target_masses[route.target];
      target.mass += values.route_masses[index];
      target.volume += route.moment.volume;
      if (route.reflected) {
        result.body_impulse[0] += 2.0 * d3q19::cx[source.incoming_direction] *
                                  values.route_masses[index];
        result.body_impulse[1] += 2.0 * d3q19::cy[source.incoming_direction] *
                                  values.route_masses[index];
        result.body_impulse[2] += 2.0 * d3q19::cz[source.incoming_direction] *
                                  values.route_masses[index];
      }
    }
  }
  result.targets.reserve(target_masses.size());
  for (auto& [key, target] : target_masses) {
    CellIndex const predecessor{key.cell[0] - d3q19::cx[key.direction],
                                key.cell[1] - d3q19::cy[key.direction],
                                key.cell[2] - d3q19::cz[key.direction]};
    if (!valid_cell(key.cell) || !valid_cell(predecessor)) {
      throw std::runtime_error("Reflected target leaves the valid grid.");
    }
    if (affected.find({predecessor, key.direction}) == affected.end()) {
      double const volume = fluid_moment(predecessor).volume;
      if (volume > 0.0) {
        target.volume += volume;
        target.mass += volume * CheckedPostCollision(postcollision, predecessor,
                                                     key.direction);
      }
    }
    double const fluid_volume = fluid_moment(key.cell).volume;
    double const roundoff =
        64.0 * std::numeric_limits<double>::epsilon() * cell_volume;
    // The absolute roundoff allowance must not hide a missing thin route.
    double const volume_tolerance =
        std::min(1.0e-3 * fluid_volume, roundoff + 1.0e-10 * fluid_volume);
    if (fluid_volume <= 0.0 ||
        std::abs(target.volume - fluid_volume) > volume_tolerance) {
      throw std::runtime_error("Reflected target volume does not close.");
    }
    result.targets.push_back({key, fluid_volume, target.mass / fluid_volume});
  }
  return result;
}

} // namespace lbm3d::test
