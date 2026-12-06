#include "SurfelSweptExchange.H"

#include <AMReX.H>
#include <AMReX_ParallelDescriptor.H>

#include <mpi.h>

#include <algorithm>
#include <array>
#include <cstdint>
#include <limits>
#include <tuple>
#include <vector>

namespace lbm3d::ibm {
namespace {

struct SweptRecord {
  std::array<int, 3> source_cell;
  int direction;
  std::uint64_t triangle_id;
  std::array<int, 3> surfel_cell;
  double volume;
};

bool Before(SweptRecord const& left, SweptRecord const& right) {
  return std::tie(left.source_cell, left.direction, left.triangle_id,
                  left.surfel_cell) <
         std::tie(right.source_cell, right.direction, right.triangle_id,
                  right.surfel_cell);
}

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

} // namespace

SweptVolumes
ExchangeSurfelSweptVolumes(std::vector<SurfelBoxData> const& local_boxes,
                           SurfelGatherPlan const& gather_plan) {
  int const ranks = amrex::ParallelDescriptor::NProcs();
  int const my_rank = amrex::ParallelDescriptor::MyProc();
  MPI_Comm const comm = amrex::ParallelDescriptor::Communicator();
  std::vector<std::vector<SweptRecord>> by_rank(ranks);
  for (auto const& route : gather_plan.routes) {
    auto const& direction =
        local_boxes[route.local_box_index].directions[route.direction_index];
    auto const& support = direction.supports[route.support_index];
    by_rank[route.source_rank].push_back(
        {support.source_cell, direction.incoming_direction,
         direction.triangle_id, direction.surfel_cell, support.volume});
  }
  std::vector<SweptRecord> records;
  records.swap(by_rank[my_rank]);
  std::vector<int> send_offsets(ranks + 1);
  for (int rank = 0; rank < ranks; ++rank) {
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
        by_rank[rank].size() <=
            std::size_t(std::numeric_limits<int>::max() / 7 -
                        send_offsets[rank]),
        "Surfel swept records exceed MPI coordinate displacement capacity.");
    send_offsets[rank + 1] = send_offsets[rank] + by_rank[rank].size();
  }
  std::vector<int> send_coordinates(7 * send_offsets.back());
  std::vector<std::uint64_t> send_ids(send_offsets.back());
  std::vector<double> send_volumes(send_offsets.back());
  for (int rank = 0; rank < ranks; ++rank) {
    int index = send_offsets[rank];
    for (auto const& record : by_rank[rank]) {
      for (int axis = 0; axis < 3; ++axis) {
        send_coordinates[7 * index + axis] = record.source_cell[axis];
        send_coordinates[7 * index + 3 + axis] = record.surfel_cell[axis];
      }
      send_coordinates[7 * index + 6] = record.direction;
      send_ids[index] = record.triangle_id;
      send_volumes[index++] = record.volume;
    }
  }
  std::vector<int> receive_counts(ranks);
  auto const send_counts = Counts(send_offsets, 1);
  BL_MPI_REQUIRE(MPI_Alltoall(send_counts.data(), 1, MPI_INT,
                              receive_counts.data(), 1, MPI_INT, comm));
  std::vector<int> receive_offsets(ranks + 1);
  for (int rank = 0; rank < ranks; ++rank) {
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
        receive_counts[rank] >= 0 &&
            receive_counts[rank] <=
                std::numeric_limits<int>::max() / 7 - receive_offsets[rank],
        "Received Surfel swept records exceed MPI displacement capacity.");
    receive_offsets[rank + 1] = receive_offsets[rank] + receive_counts[rank];
  }
  std::vector<int> receive_coordinates(7 * receive_offsets.back());
  std::vector<std::uint64_t> receive_ids(receive_offsets.back());
  std::vector<double> receive_volumes(receive_offsets.back());
  auto const send_coordinate_counts = Counts(send_offsets, 7);
  auto const send_coordinate_offsets = Scaled(send_offsets, 7);
  auto const receive_coordinate_counts = Counts(receive_offsets, 7);
  auto const receive_coordinate_offsets = Scaled(receive_offsets, 7);
  BL_MPI_REQUIRE(MPI_Alltoallv(
      send_coordinates.data(), send_coordinate_counts.data(),
      send_coordinate_offsets.data(), MPI_INT, receive_coordinates.data(),
      receive_coordinate_counts.data(), receive_coordinate_offsets.data(),
      MPI_INT, comm));
  BL_MPI_REQUIRE(MPI_Alltoallv(send_ids.data(), send_counts.data(),
                               send_offsets.data(), MPI_UINT64_T,
                               receive_ids.data(), receive_counts.data(),
                               receive_offsets.data(), MPI_UINT64_T, comm));
  BL_MPI_REQUIRE(MPI_Alltoallv(send_volumes.data(), send_counts.data(),
                               send_offsets.data(), MPI_DOUBLE,
                               receive_volumes.data(), receive_counts.data(),
                               receive_offsets.data(), MPI_DOUBLE, comm));
  records.reserve(records.size() + receive_volumes.size());
  for (int index = 0; index < receive_volumes.size(); ++index) {
    records.push_back(
        {{receive_coordinates[7 * index], receive_coordinates[7 * index + 1],
          receive_coordinates[7 * index + 2]},
         receive_coordinates[7 * index + 6],
         receive_ids[index],
         {receive_coordinates[7 * index + 3],
          receive_coordinates[7 * index + 4],
          receive_coordinates[7 * index + 5]},
         receive_volumes[index]});
  }
  std::sort(records.begin(), records.end(), Before);
  SweptVolumes swept;
  for (auto const& record : records) {
    swept[{record.source_cell, record.direction}] += record.volume;
  }
  return swept;
}

} // namespace lbm3d::ibm
