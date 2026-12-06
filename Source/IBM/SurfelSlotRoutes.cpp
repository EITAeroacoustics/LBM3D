#include "SurfelSlotRoutes.H"
#include "SurfelGrid.H"

#include <AMReX.H>
#include <AMReX_ParallelDescriptor.H>

#include <mpi.h>

#include <algorithm>
#include <array>
#include <limits>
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

bool TargetOrder(DirectTransportRecord const& left,
                 DirectTransportRecord const& right) {
  return left.target_cell < right.target_cell ||
         (left.target_cell == right.target_cell &&
          left.direction < right.direction);
}

struct PendingRecord {
  DirectTransportRecord transport;
  int local_source = -1;
  int remote_receive = -1;
};

} // namespace

OddDirectRoutePlan
BuildOddDirectRoutePlan(std::vector<DirectTransportRecord> const& source_owned,
                        amrex::BoxArray const& boxes,
                        amrex::DistributionMapping const& mapping,
                        amrex::Geometry const& geometry) {
  int const ranks = amrex::ParallelDescriptor::NProcs();
  int const my_rank = amrex::ParallelDescriptor::MyProc();
  MPI_Comm const comm = amrex::ParallelDescriptor::Communicator();
  OddDirectRoutePlan plan;
  plan.source_record_count = source_owned.size();
  AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
      source_owned.size() <= std::size_t(std::numeric_limits<int>::max() / 4),
      "Odd Surfel source records exceed MPI key displacement capacity.");
  std::vector<std::vector<int>> by_rank(ranks);
  std::vector<PendingRecord> pending;
  for (int index = 0; index < source_owned.size(); ++index) {
    auto const& record = source_owned[index];
    AMREX_ALWAYS_ASSERT(
        detail::OwnerOfCell(record.source_cell, boxes, mapping) == my_rank);
    int const target_rank =
        detail::OwnerOfCell(record.target_cell, boxes, mapping);
    if (target_rank == my_rank) {
      pending.push_back({record, index, -1});
    } else {
      by_rank[target_rank].push_back(index);
    }
  }
  plan.send_offsets.resize(ranks + 1);
  for (int rank = 0; rank < ranks; ++rank) {
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
        by_rank[rank].size() <=
            std::size_t(std::numeric_limits<int>::max() / 4 -
                        plan.send_offsets[rank]),
        "Odd Surfel routes exceed MPI key displacement capacity.");
    plan.send_offsets[rank + 1] =
        plan.send_offsets[rank] + by_rank[rank].size();
    plan.send_indices.insert(plan.send_indices.end(), by_rank[rank].begin(),
                             by_rank[rank].end());
  }
  std::vector<int> send_keys(4 * plan.send_indices.size());
  std::vector<double> send_volumes(3 * plan.send_indices.size());
  for (int index = 0; index < plan.send_indices.size(); ++index) {
    auto const& record = source_owned[plan.send_indices[index]];
    for (int axis = 0; axis < 3; ++axis) {
      send_keys[4 * index + axis] = record.target_cell[axis];
    }
    send_keys[4 * index + 3] = record.direction;
    send_volumes[3 * index] = record.source_volume;
    send_volumes[3 * index + 1] = record.target_volume;
    send_volumes[3 * index + 2] = record.swept_volume;
  }
  std::vector<int> receive_counts(ranks);
  auto const send_counts = Counts(plan.send_offsets, 1);
  BL_MPI_REQUIRE(MPI_Alltoall(send_counts.data(), 1, MPI_INT,
                              receive_counts.data(), 1, MPI_INT, comm));
  plan.receive_offsets.resize(ranks + 1);
  for (int rank = 0; rank < ranks; ++rank) {
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
        receive_counts[rank] >= 0 &&
            receive_counts[rank] <= std::numeric_limits<int>::max() / 4 -
                                        plan.receive_offsets[rank],
        "Received odd Surfel routes exceed MPI key displacement capacity.");
    plan.receive_offsets[rank + 1] =
        plan.receive_offsets[rank] + receive_counts[rank];
  }
  std::vector<int> receive_keys(4 * plan.receive_offsets.back());
  std::vector<double> receive_volumes(3 * plan.receive_offsets.back());
  auto const send_key_counts = Counts(plan.send_offsets, 4);
  auto const send_key_offsets = Scaled(plan.send_offsets, 4);
  auto const receive_key_counts = Counts(plan.receive_offsets, 4);
  auto const receive_key_offsets = Scaled(plan.receive_offsets, 4);
  auto const send_volume_counts = Counts(plan.send_offsets, 3);
  auto const send_volume_offsets = Scaled(plan.send_offsets, 3);
  auto const receive_volume_counts = Counts(plan.receive_offsets, 3);
  auto const receive_volume_offsets = Scaled(plan.receive_offsets, 3);
  BL_MPI_REQUIRE(MPI_Alltoallv(send_keys.data(), send_key_counts.data(),
                               send_key_offsets.data(), MPI_INT,
                               receive_keys.data(), receive_key_counts.data(),
                               receive_key_offsets.data(), MPI_INT, comm));
  BL_MPI_REQUIRE(
      MPI_Alltoallv(send_volumes.data(), send_volume_counts.data(),
                    send_volume_offsets.data(), MPI_DOUBLE,
                    receive_volumes.data(), receive_volume_counts.data(),
                    receive_volume_offsets.data(), MPI_DOUBLE, comm));
  pending.reserve(pending.size() + plan.receive_offsets.back());
  for (int index = 0; index < plan.receive_offsets.back(); ++index) {
    std::array<int, 3> const target{receive_keys[4 * index],
                                    receive_keys[4 * index + 1],
                                    receive_keys[4 * index + 2]};
    int const direction = receive_keys[4 * index + 3];
    std::array<int, 3> source{};
    AMREX_ALWAYS_ASSERT(
        detail::ShiftCell(target, direction, -1, geometry, source));
    double const source_volume = receive_volumes[3 * index];
    double const swept_volume = receive_volumes[3 * index + 2];
    pending.push_back({{source, target, direction, source_volume,
                        receive_volumes[3 * index + 1], swept_volume,
                        std::max(0.0, source_volume - swept_volume)},
                       -1,
                       index});
  }
  std::sort(pending.begin(), pending.end(),
            [](PendingRecord const& left, PendingRecord const& right) {
              return TargetOrder(left.transport, right.transport);
            });
  plan.records.reserve(pending.size());
  plan.local_source_for_record.reserve(pending.size());
  plan.remote_receive_for_record.reserve(pending.size());
  for (auto const& item : pending) {
    plan.records.push_back(item.transport);
    plan.local_source_for_record.push_back(item.local_source);
    plan.remote_receive_for_record.push_back(item.remote_receive);
  }
  return plan;
}

std::vector<double>
RouteOddDirectPostCollision(OddDirectRoutePlan const& plan,
                            std::vector<double> const& source_post_collision) {
  AMREX_ALWAYS_ASSERT(source_post_collision.size() == plan.source_record_count);
  std::vector<double> send_values(plan.send_indices.size());
  for (int index = 0; index < plan.send_indices.size(); ++index) {
    send_values[index] = source_post_collision[plan.send_indices[index]];
  }
  std::vector<double> receive_values(plan.receive_offsets.back());
  auto const send_counts = Counts(plan.send_offsets, 1);
  auto const receive_counts = Counts(plan.receive_offsets, 1);
  BL_MPI_REQUIRE(MPI_Alltoallv(send_values.data(), send_counts.data(),
                               plan.send_offsets.data(), MPI_DOUBLE,
                               receive_values.data(), receive_counts.data(),
                               plan.receive_offsets.data(), MPI_DOUBLE,
                               amrex::ParallelDescriptor::Communicator()));
  std::vector<double> target_values(plan.records.size());
  for (int index = 0; index < target_values.size(); ++index) {
    int const local = plan.local_source_for_record[index];
    int const remote = plan.remote_receive_for_record[index];
    target_values[index] =
        local >= 0 ? source_post_collision[local] : receive_values[remote];
  }
  return target_values;
}

} // namespace lbm3d::ibm
