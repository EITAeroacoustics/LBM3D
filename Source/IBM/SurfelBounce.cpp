#include "SurfelBounce.H"

#include <D3Q19.H>

#include <AMReX.H>

#include <algorithm>
#include <cmath>

namespace lbm3d::ibm {

BounceResult ComputeNoSlipBounce(std::vector<SurfelBoxData> const& local_boxes,
                                 SurfelGatherPlan const& gather_plan,
                                 std::vector<SurfelSample> const& samples,
                                 std::array<double, 3> const& moment_center) {
  AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
      samples.size() == gather_plan.routes.size(),
      "Surfel bounce samples must match the gather plan routes.");
  BounceResult result;
  result.contributions.reserve(samples.size());
  int route_index = 0;
  for (int box = 0; box < local_boxes.size(); ++box) {
    auto const& directions = local_boxes[box].directions;
    for (int direction_index = 0; direction_index < directions.size();
         ++direction_index) {
      auto const& direction = directions[direction_index];
      double overlap_volume = 0.0;
      double incoming_mass = 0.0;
      double mean_density = 0.0;
      std::array<double, 3> mean_velocity{};
      for (int support = 0; support < direction.supports.size(); ++support) {
        auto const& route = gather_plan.routes[route_index + support];
        AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
            route.local_box_index == box &&
                route.direction_index == direction_index &&
                route.support_index == support,
            "Surfel bounce route order must follow local direction supports.");
        double const volume = direction.supports[support].volume;
        overlap_volume += volume;
        auto const& sample = samples[route_index + support];
        incoming_mass += volume * sample.post_collision_population;
        mean_density += volume * sample.rho;
        for (int axis = 0; axis < 3; ++axis) {
          mean_velocity[axis] += volume * sample.velocity[axis];
        }
      }
      AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
          overlap_volume > 0.0,
          "Surfel bounce direction must have positive overlap volume.");
      int const q = direction.incoming_direction;
      int const outgoing = d3q19::opposite[q];
      double const reflected = incoming_mass / overlap_volume;
      mean_density /= overlap_volume;
      for (double& component : mean_velocity) {
        component /= overlap_volume;
      }
      double const projected_mean = d3q19::cx[outgoing] * mean_velocity[0] +
                                    d3q19::cy[outgoing] * mean_velocity[1] +
                                    d3q19::cz[outgoing] * mean_velocity[2];
      double const weight = double(d3q19::weight_numerators[outgoing]) / 36.0;
      double const scatter_coefficient =
          3.0 * mean_density * weight * (1.0 + 3.0 * projected_mean);
      // The volume-weighted velocity difference sums to zero for this
      // Surfel-direction pair, so scattering preserves reflected mass.
      double scattered_mass = 0.0;
      for (int support_index = 0; support_index < direction.supports.size();
           ++support_index) {
        auto const& support = direction.supports[support_index];
        auto const& sample = samples[route_index + support_index];
        double const velocity_difference =
            d3q19::cx[outgoing] * (sample.velocity[0] - mean_velocity[0]) +
            d3q19::cy[outgoing] * (sample.velocity[1] - mean_velocity[1]) +
            d3q19::cz[outgoing] * (sample.velocity[2] - mean_velocity[2]);
        double const mass =
            support.volume *
            (reflected + scatter_coefficient * velocity_difference);
        result.contributions.push_back(
            {direction.triangle_id, direction.surfel_cell, support.source_cell,
             q, outgoing, mass});
        scattered_mass += mass;
      }
      result.incoming_mass += incoming_mass;
      result.outgoing_mass += scattered_mass;
      result.maximum_direction_mass_residual =
          std::max(result.maximum_direction_mass_residual,
                   std::abs(scattered_mass - incoming_mass));
      std::array<double, 3> const impulse{2.0 * incoming_mass * d3q19::cx[q],
                                          2.0 * incoming_mass * d3q19::cy[q],
                                          2.0 * incoming_mass * d3q19::cz[q]};
      std::array<double, 3> const radius{
          direction.centroid[0] - moment_center[0],
          direction.centroid[1] - moment_center[1],
          direction.centroid[2] - moment_center[2]};
      for (int axis = 0; axis < 3; ++axis) {
        result.body_impulse[axis] += impulse[axis];
      }
      result.body_torque_impulse[0] +=
          radius[1] * impulse[2] - radius[2] * impulse[1];
      result.body_torque_impulse[1] +=
          radius[2] * impulse[0] - radius[0] * impulse[2];
      result.body_torque_impulse[2] +=
          radius[0] * impulse[1] - radius[1] * impulse[0];
      route_index += direction.supports.size();
    }
  }
  AMREX_ALWAYS_ASSERT(route_index == samples.size());
  return result;
}

} // namespace lbm3d::ibm
