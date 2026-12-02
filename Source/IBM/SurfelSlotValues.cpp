#include "SurfelSlotValues.H"

#include <D3Q19.H>

#include <AMReX.H>

#include <map>
#include <utility>
#include <vector>

namespace lbm3d::ibm {
namespace {

using SlotKey = std::pair<std::array<int, 3>, int>;

struct SlotMass {
  SurfelSlotValue value;
  double target_volume;
  double mass;
};

} // namespace

std::vector<SurfelSlotValue>
AssembleSurfelSlotValues(std::vector<DirectTransportRecord> const& direct,
                         std::vector<double> const& post_collision,
                         std::vector<BounceSlotMass> const& bounce,
                         bool odd_step) {
  AMREX_ALWAYS_ASSERT(direct.size() == post_collision.size());
  std::map<SlotKey, SlotMass> slots;
  for (int index = 0; index < direct.size(); ++index) {
    auto const& record = direct[index];
    AMREX_ALWAYS_ASSERT(record.target_volume > 0.0);
    std::array<int, 3> const slot_cell =
        odd_step ? record.target_cell : record.source_cell;
    int const slot_component =
        odd_step ? record.direction : d3q19::opposite[record.direction];
    double const mass = record.direct_volume > 0.0
                            ? record.direct_volume * post_collision[index]
                            : 0.0;
    auto const [it, inserted] =
        slots.emplace(SlotKey{slot_cell, slot_component},
                      SlotMass{{record.target_cell, record.direction, slot_cell,
                                slot_component, 0.0},
                               record.target_volume,
                               mass});
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
        inserted, "Each Surfel target population needs one direct writer.");
    (void)it;
  }
  for (auto const& contribution : bounce) {
    SlotKey const key{contribution.slot_cell, contribution.slot_component};
    auto const found = slots.find(key);
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
        found != slots.end(),
        "Surfel bounce target has no matching direct transport record.");
    AMREX_ALWAYS_ASSERT(found->second.value.target_cell ==
                        contribution.key.target_cell);
    AMREX_ALWAYS_ASSERT(found->second.value.direction ==
                        contribution.key.outgoing_direction);
    found->second.mass += contribution.mass;
  }
  std::vector<SurfelSlotValue> values;
  values.reserve(slots.size());
  for (auto& [key, slot] : slots) {
    (void)key;
    slot.value.population = slot.mass / slot.target_volume;
    values.push_back(slot.value);
  }
  return values;
}

} // namespace lbm3d::ibm
