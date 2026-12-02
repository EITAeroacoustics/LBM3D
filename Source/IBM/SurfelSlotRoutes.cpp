#include "SurfelSlotRoutes.H"
#include "SurfelGrid.H"

#include <AMReX.H>
#include <AMReX_ParallelDescriptor.H>

#include <mpi.h>

#include <algorithm>
#include <array>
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

} // namespace

std::vector<DirectTransportRecord>
RouteOddDirectRecords(std::vector<DirectTransportRecord> const& source_owned,
                      amrex::BoxArray const& boxes,
                      amrex::DistributionMapping const& mapping,
                      amrex::Geometry const& geometry) {
  int const ranks = amrex::ParallelDescriptor::NProcs();
  int const my_rank = amrex::ParallelDescriptor::MyProc();
  MPI_Comm const comm = amrex::ParallelDescriptor::Communicator();
  std::vector<std::vector<DirectTransportRecord>> by_rank(ranks);
  for (auto const& record : source_owned) {
    AMREX_ALWAYS_ASSERT(
        detail::OwnerOfCell(record.source_cell, boxes, mapping) == my_rank);
    int const target_rank =
        detail::OwnerOfCell(record.target_cell, boxes, mapping);
    by_rank[target_rank].push_back(record);
  }
  std::vector<DirectTransportRecord> target_owned;
  target_owned.swap(by_rank[my_rank]);
  std::vector<int> send_offsets(ranks + 1);
  for (int rank = 0; rank < ranks; ++rank) {
    send_offsets[rank + 1] = send_offsets[rank] + by_rank[rank].size();
  }
  std::vector<int> send_keys(4 * send_offsets.back());
  std::vector<double> send_volumes(3 * send_offsets.back());
  for (int rank = 0; rank < ranks; ++rank) {
    int index = send_offsets[rank];
    for (auto const& record : by_rank[rank]) {
      for (int axis = 0; axis < 3; ++axis) {
        send_keys[4 * index + axis] = record.target_cell[axis];
      }
      send_keys[4 * index + 3] = record.direction;
      send_volumes[3 * index] = record.source_volume;
      send_volumes[3 * index + 1] = record.target_volume;
      send_volumes[3 * index + 2] = record.swept_volume;
      ++index;
    }
  }
  std::vector<int> receive_counts(ranks);
  auto const send_counts = Counts(send_offsets, 1);
  MPI_Alltoall(send_counts.data(), 1, MPI_INT, receive_counts.data(), 1,
               MPI_INT, comm);
  std::vector<int> receive_offsets(ranks + 1);
  for (int rank = 0; rank < ranks; ++rank) {
    receive_offsets[rank + 1] = receive_offsets[rank] + receive_counts[rank];
  }
  std::vector<int> receive_keys(4 * receive_offsets.back());
  std::vector<double> receive_volumes(3 * receive_offsets.back());
  auto const send_key_counts = Counts(send_offsets, 4);
  auto const send_key_offsets = Scaled(send_offsets, 4);
  auto const receive_key_counts = Counts(receive_offsets, 4);
  auto const receive_key_offsets = Scaled(receive_offsets, 4);
  auto const send_volume_counts = Counts(send_offsets, 3);
  auto const send_volume_offsets = Scaled(send_offsets, 3);
  auto const receive_volume_counts = Counts(receive_offsets, 3);
  auto const receive_volume_offsets = Scaled(receive_offsets, 3);
  MPI_Alltoallv(send_keys.data(), send_key_counts.data(),
                send_key_offsets.data(), MPI_INT, receive_keys.data(),
                receive_key_counts.data(), receive_key_offsets.data(), MPI_INT,
                comm);
  MPI_Alltoallv(send_volumes.data(), send_volume_counts.data(),
                send_volume_offsets.data(), MPI_DOUBLE, receive_volumes.data(),
                receive_volume_counts.data(), receive_volume_offsets.data(),
                MPI_DOUBLE, comm);
  target_owned.reserve(target_owned.size() + receive_offsets.back());
  for (int index = 0; index < receive_offsets.back(); ++index) {
    std::array<int, 3> const target{receive_keys[4 * index],
                                    receive_keys[4 * index + 1],
                                    receive_keys[4 * index + 2]};
    int const direction = receive_keys[4 * index + 3];
    std::array<int, 3> source{};
    AMREX_ALWAYS_ASSERT(
        detail::ShiftCell(target, direction, -1, geometry, source));
    double const source_volume = receive_volumes[3 * index];
    double const swept_volume = receive_volumes[3 * index + 2];
    target_owned.push_back({source, target, direction, source_volume,
                            receive_volumes[3 * index + 1], swept_volume,
                            std::max(0.0, source_volume - swept_volume)});
  }
  std::sort(target_owned.begin(), target_owned.end(), TargetOrder);
  return target_owned;
}

} // namespace lbm3d::ibm
