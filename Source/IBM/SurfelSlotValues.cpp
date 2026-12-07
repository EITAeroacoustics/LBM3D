#include "SurfelSlotValues.H"

#include <D3Q19.H>

#include <AMReX.H>

#include <cstddef>
#include <limits>
#include <map>
#include <utility>
#include <vector>

namespace lbm3d::ibm {
namespace {

using SlotKey = std::pair<std::array<int, 3>, int>;

} // namespace

SurfelSlotPlan
BuildSurfelSlotPlan(std::vector<DirectTransportRecord> const& direct,
                    std::vector<BounceSlotMass> const& bounce_addresses,
                    bool odd_step) {
  AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
      direct.size() <= std::size_t(std::numeric_limits<int>::max()) &&
          bounce_addresses.size() <=
              std::size_t(std::numeric_limits<int>::max()),
      "Surfel slot plan exceeds the GPU index range.");
  std::map<SlotKey, SurfelSlotEntry> slots;
  for (int index = 0; index < direct.size(); ++index) {
    auto const& record = direct[index];
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
        record.target_volume > 0.0,
        "Surfel direct target must have positive fluid volume.");
    std::array<int, 3> const slot_cell =
        odd_step ? record.target_cell : record.source_cell;
    int const slot_component =
        odd_step ? record.direction : d3q19::opposite[record.direction];
    auto const [it, inserted] =
        slots.emplace(SlotKey{slot_cell, slot_component},
                      SurfelSlotEntry{{record.target_cell, record.direction,
                                       slot_cell, slot_component, 0.0},
                                      index,
                                      record.direct_volume,
                                      record.target_volume});
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
        inserted, "Each Surfel target population needs one direct writer.");
    (void)it;
  }
  SurfelSlotPlan plan;
  plan.entries.reserve(slots.size());
  plan.bounce_offsets.reserve(slots.size() + 1);
  int bounce_index = 0;
  for (auto const& [key, slot] : slots) {
    (void)key;
    plan.entries.push_back(slot);
    plan.bounce_offsets.push_back(bounce_index);
    while (bounce_index < bounce_addresses.size() &&
           SlotKey{bounce_addresses[bounce_index].slot_cell,
                   bounce_addresses[bounce_index].slot_component} == key) {
      auto const& bounce = bounce_addresses[bounce_index];
      AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
          slot.value.target_cell == bounce.key.target_cell,
          "Surfel bounce target cell differs from its direct slot.");
      AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
          slot.value.direction == bounce.key.outgoing_direction,
          "Surfel bounce direction differs from its direct slot.");
      ++bounce_index;
    }
  }
  plan.bounce_offsets.push_back(bounce_index);
  AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
      bounce_index == bounce_addresses.size(),
      "Surfel bounce target has no matching direct transport record.");
  return plan;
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
    auto value = slot.value;
    value.population = mass / slot.target_volume;
    values.push_back(value);
  }
  return values;
}

} // namespace lbm3d::ibm
