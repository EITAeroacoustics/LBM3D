#include "SurfelReference.H"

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
      std::vector<double> volumes;
      volumes.reserve(direction.supports.size());
      double overlap_volume = 0.0;
      for (int support = 0; support < direction.supports.size(); ++support) {
        auto const& route = gather_plan.routes[route_index + support];
        AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
            route.local_box_index == box &&
                route.direction_index == direction_index &&
                route.support_index == support,
            "Surfel bounce route order must follow local direction supports.");
        volumes.push_back(direction.supports[support].volume);
        overlap_volume += direction.supports[support].volume;
      }
      AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
          overlap_volume > 0.0,
          "Surfel bounce direction must have positive overlap volume.");
      int const q = direction.incoming_direction;
      int const outgoing = d3q19::opposite[q];
      std::vector<double> masses(direction.supports.size());
      auto const bounce = ScatterDirection(
          direction.supports.size(), d3q19::cx[outgoing], d3q19::cy[outgoing],
          d3q19::cz[outgoing],
          double(d3q19::weight_numerators[outgoing]) /
              double(d3q19::weight_denominator),
          volumes.data(), samples.data() + route_index, masses.data());
      for (int support_index = 0; support_index < direction.supports.size();
           ++support_index) {
        auto const& support = direction.supports[support_index];
        result.contributions.push_back(
            {direction.triangle_id, direction.surfel_cell, support.source_cell,
             q, outgoing, masses[support_index]});
      }
      result.incoming_mass += bounce.incoming_mass;
      result.outgoing_mass += bounce.outgoing_mass;
      result.maximum_direction_mass_residual =
          std::max(result.maximum_direction_mass_residual,
                   std::abs(bounce.outgoing_mass - bounce.incoming_mass));
      std::array<double, 3> const impulse{
          2.0 * bounce.incoming_mass * d3q19::cx[q],
          2.0 * bounce.incoming_mass * d3q19::cy[q],
          2.0 * bounce.incoming_mass * d3q19::cz[q]};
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
  AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
      route_index == samples.size(),
      "Surfel sample count differs from its direction support plan.");
  return result;
}

std::vector<SurfelSlotValue>
AssembleSurfelSlotValues(SurfelSlotPlan const& plan,
                         std::vector<double> const& post_collision,
                         std::vector<BounceSlotMass> const& bounce) {
  AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
      plan.bounce_offsets.back() == bounce.size(),
      "Surfel bounce mass count differs from the slot plan.");
  std::vector<SurfelSlotValue> values;
  values.reserve(plan.entries.size());
  for (int index = 0; index < plan.entries.size(); ++index) {
    auto const& slot = plan.entries[index];
    double mass = slot.direct_volume > 0.0
                      ? slot.direct_volume * post_collision[slot.direct_index]
                      : 0.0;
    for (int contribution = plan.bounce_offsets[index];
         contribution < plan.bounce_offsets[index + 1]; ++contribution) {
      mass += bounce[contribution].mass;
    }
    values.push_back({slot.address.target_cell, slot.address.direction,
                      mass / slot.target_volume});
  }
  return values;
}

} // namespace lbm3d::ibm
