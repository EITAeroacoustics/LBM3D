#include "SurfelBounceRoutes.H"
#include "SurfelGrid.H"

#include <D3Q19.H>

#include <AMReX.H>
#include <AMReX_ParallelDescriptor.H>

#include <mpi.h>

#include <algorithm>
#include <limits>
#include <numeric>
#include <tuple>
#include <vector>

namespace lbm3d::ibm {
namespace {

std::vector<int> Counts(std::vector<int> const& offsets, int stride) {
  std::vector<int> values(offsets.size() - 1);
  for (int rank = 0; rank < values.size(); ++rank) {
    values[rank] = stride * (offsets[rank + 1] - offsets[rank]);
  }
  return values;
}

std::vector<int> Scaled(std::vector<int> const& offsets, int stride) {
  std::vector<int> values(offsets.size() - 1);
  for (int rank = 0; rank < values.size(); ++rank) {
    values[rank] = stride * offsets[rank];
  }
  return values;
}

BounceSlotKey KeyOf(BounceContribution const& contribution) {
  return {contribution.triangle_id, contribution.surfel_cell,
          contribution.target_cell, contribution.outgoing_direction};
}

bool SameKey(BounceSlotKey const& left, BounceSlotKey const& right) {
  return std::tie(left.triangle_id, left.surfel_cell, left.target_cell,
                  left.outgoing_direction) ==
         std::tie(right.triangle_id, right.surfel_cell, right.target_cell,
                  right.outgoing_direction);
}

bool Before(BounceSlotMass const& left, BounceSlotMass const& right) {
  return std::tie(left.slot_cell, left.slot_component, left.key.triangle_id,
                  left.key.surfel_cell, left.key.target_cell) <
         std::tie(right.slot_cell, right.slot_component, right.key.triangle_id,
                  right.key.surfel_cell, right.key.target_cell);
}

BounceSlotMass MakeSlotMass(BounceSlotKey const& key, double mass,
                            bool odd_step, amrex::Geometry const& geometry) {
  std::array<int, 3> slot = key.target_cell;
  if (!odd_step) {
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
        detail::ShiftCell(key.target_cell, key.outgoing_direction, -1, geometry,
                          slot),
        "Even-step Surfel bounce slot leaves the physical domain.");
  }
  int const component = odd_step ? key.outgoing_direction
                                 : d3q19::opposite[key.outgoing_direction];
  return {key, slot, component, mass};
}

} // namespace

SurfelBounceRoutePlan
BuildSurfelBounceRoutePlan(std::vector<SurfelBoxData> const& local_boxes,
                           amrex::BoxArray const& boxes,
                           amrex::DistributionMapping const& mapping,
                           amrex::Geometry const& geometry, bool odd_step) {
  int const ranks = amrex::ParallelDescriptor::NProcs();
  int const my_rank = amrex::ParallelDescriptor::MyProc();
  MPI_Comm const comm = amrex::ParallelDescriptor::Communicator();
  SurfelBounceRoutePlan plan;
  plan.odd_step = odd_step;
  std::vector<std::vector<int>> by_rank(ranks);
  for (auto const& box : local_boxes) {
    for (auto const& direction : box.directions) {
      for (auto const& support : direction.supports) {
        BounceSlotKey const key{direction.triangle_id, direction.surfel_cell,
                                support.source_cell,
                                d3q19::opposite[direction.incoming_direction]};
        auto const slot = MakeSlotMass(key, 0.0, odd_step, geometry);
        int const owner = detail::OwnerOfCell(slot.slot_cell, boxes, mapping);
        AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
            plan.source_keys.size() <
                std::size_t(std::numeric_limits<int>::max() / 7),
            "Surfel bounce sources exceed MPI coordinate displacement "
            "capacity.");
        int const index = plan.source_keys.size();
        plan.source_keys.push_back(key);
        if (owner == my_rank) {
          plan.local_indices.push_back(index);
        } else {
          by_rank[owner].push_back(index);
        }
      }
    }
  }
  plan.send_offsets.resize(ranks + 1);
  for (int rank = 0; rank < ranks; ++rank) {
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
        by_rank[rank].size() <=
            std::size_t(std::numeric_limits<int>::max() / 7 -
                        plan.send_offsets[rank]),
        "Surfel bounce routes exceed MPI coordinate displacement capacity.");
    plan.send_offsets[rank + 1] =
        plan.send_offsets[rank] + by_rank[rank].size();
    plan.send_indices.insert(plan.send_indices.end(), by_rank[rank].begin(),
                             by_rank[rank].end());
  }
  auto const send_counts = Counts(plan.send_offsets, 1);
  std::vector<int> receive_counts(ranks);
  BL_MPI_REQUIRE(MPI_Alltoall(send_counts.data(), 1, MPI_INT,
                              receive_counts.data(), 1, MPI_INT, comm));
  plan.receive_offsets.resize(ranks + 1);
  for (int rank = 0; rank < ranks; ++rank) {
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
        receive_counts[rank] >= 0 &&
            receive_counts[rank] <= std::numeric_limits<int>::max() / 7 -
                                        plan.receive_offsets[rank],
        "Received Surfel bounce routes exceed MPI displacement capacity.");
    plan.receive_offsets[rank + 1] =
        plan.receive_offsets[rank] + receive_counts[rank];
  }
  std::vector<int> send_coordinates(7 * plan.send_indices.size());
  std::vector<std::uint64_t> send_ids(plan.send_indices.size());
  for (int index = 0; index < plan.send_indices.size(); ++index) {
    auto const& key = plan.source_keys[plan.send_indices[index]];
    for (int axis = 0; axis < 3; ++axis) {
      send_coordinates[7 * index + axis] = key.surfel_cell[axis];
      send_coordinates[7 * index + 3 + axis] = key.target_cell[axis];
    }
    send_coordinates[7 * index + 6] = key.outgoing_direction;
    send_ids[index] = key.triangle_id;
  }
  std::vector<int> receive_coordinates(7 * plan.receive_offsets.back());
  std::vector<std::uint64_t> receive_ids(plan.receive_offsets.back());
  auto const send_coordinate_counts = Counts(plan.send_offsets, 7);
  auto const send_coordinate_offsets = Scaled(plan.send_offsets, 7);
  auto const receive_coordinate_counts = Counts(plan.receive_offsets, 7);
  auto const receive_coordinate_offsets = Scaled(plan.receive_offsets, 7);
  BL_MPI_REQUIRE(MPI_Alltoallv(
      send_coordinates.data(), send_coordinate_counts.data(),
      send_coordinate_offsets.data(), MPI_INT, receive_coordinates.data(),
      receive_coordinate_counts.data(), receive_coordinate_offsets.data(),
      MPI_INT, comm));
  BL_MPI_REQUIRE(MPI_Alltoallv(
      send_ids.data(), send_counts.data(), plan.send_offsets.data(),
      MPI_UINT64_T, receive_ids.data(), receive_counts.data(),
      plan.receive_offsets.data(), MPI_UINT64_T, comm));
  plan.receive_keys.reserve(plan.receive_offsets.back());
  for (int index = 0; index < plan.receive_offsets.back(); ++index) {
    plan.receive_keys.push_back(
        {receive_ids[index],
         {receive_coordinates[7 * index], receive_coordinates[7 * index + 1],
          receive_coordinates[7 * index + 2]},
         {receive_coordinates[7 * index + 3],
          receive_coordinates[7 * index + 4],
          receive_coordinates[7 * index + 5]},
         receive_coordinates[7 * index + 6]});
  }
  auto const static_slots = BounceSlotAddresses(plan, geometry);
  plan.sorted_indices.resize(static_slots.size());
  std::iota(plan.sorted_indices.begin(), plan.sorted_indices.end(), 0);
  std::sort(
      plan.sorted_indices.begin(), plan.sorted_indices.end(),
      [&](int a, int b) { return Before(static_slots[a], static_slots[b]); });
  return plan;
}

std::vector<BounceSlotMass>
BounceSlotAddresses(SurfelBounceRoutePlan const& plan,
                    amrex::Geometry const& geometry) {
  std::vector<BounceSlotMass> slots;
  slots.reserve(plan.local_indices.size() + plan.receive_keys.size());
  for (int index : plan.local_indices) {
    slots.push_back(
        MakeSlotMass(plan.source_keys[index], 0.0, plan.odd_step, geometry));
  }
  for (auto const& key : plan.receive_keys) {
    slots.push_back(MakeSlotMass(key, 0.0, plan.odd_step, geometry));
  }
  if (!plan.sorted_indices.empty()) {
    std::vector<BounceSlotMass> ordered;
    ordered.reserve(slots.size());
    for (int index : plan.sorted_indices) {
      ordered.push_back(slots[index]);
    }
    return ordered;
  }
  return slots;
}

std::vector<BounceSlotMass>
RouteSurfelBounceMass(SurfelBounceRoutePlan const& plan,
                      std::vector<BounceContribution> const& contributions,
                      amrex::Geometry const& geometry) {
  AMREX_ALWAYS_ASSERT(contributions.size() == plan.source_keys.size());
  MPI_Comm const comm = amrex::ParallelDescriptor::Communicator();
  std::vector<BounceSlotMass> result;
  result.reserve(plan.local_indices.size() + plan.receive_keys.size());
  for (int index : plan.local_indices) {
    auto const& contribution = contributions[index];
    AMREX_ALWAYS_ASSERT(SameKey(KeyOf(contribution), plan.source_keys[index]));
    result.push_back(MakeSlotMass(plan.source_keys[index], contribution.mass,
                                  plan.odd_step, geometry));
  }
  std::vector<double> send_masses(plan.send_indices.size());
  for (int index = 0; index < plan.send_indices.size(); ++index) {
    int const source = plan.send_indices[index];
    AMREX_ALWAYS_ASSERT(
        SameKey(KeyOf(contributions[source]), plan.source_keys[source]));
    send_masses[index] = contributions[source].mass;
  }
  std::vector<double> receive_masses(plan.receive_keys.size());
  auto const send_counts = Counts(plan.send_offsets, 1);
  auto const receive_counts = Counts(plan.receive_offsets, 1);
  BL_MPI_REQUIRE(MPI_Alltoallv(send_masses.data(), send_counts.data(),
                               plan.send_offsets.data(), MPI_DOUBLE,
                               receive_masses.data(), receive_counts.data(),
                               plan.receive_offsets.data(), MPI_DOUBLE, comm));
  for (int index = 0; index < plan.receive_keys.size(); ++index) {
    result.push_back(MakeSlotMass(plan.receive_keys[index],
                                  receive_masses[index], plan.odd_step,
                                  geometry));
  }
  std::vector<BounceSlotMass> ordered;
  ordered.reserve(result.size());
  for (int index : plan.sorted_indices) {
    ordered.push_back(result[index]);
  }
  return ordered;
}

} // namespace lbm3d::ibm
