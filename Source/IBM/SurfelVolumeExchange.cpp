#include "SurfelVolumeExchange.H"

#include <D3Q19.H>

#include <AMReX.H>
#include <AMReX_ParallelDescriptor.H>

#include <mpi.h>

#include <array>
#include <vector>

namespace lbm3d::ibm {
namespace {

bool ShiftCell(std::array<int, 3> const& cell, int q,
               amrex::Geometry const& geometry, std::array<int, 3>& neighbor) {
  int const delta[3]{d3q19::cx[q], d3q19::cy[q], d3q19::cz[q]};
  auto const& domain = geometry.Domain();
  for (int axis = 0; axis < 3; ++axis) {
    int coordinate = cell[axis] + delta[axis];
    if (coordinate < domain.smallEnd(axis)) {
      if (!geometry.isPeriodic(axis)) {
        return false;
      }
      coordinate += domain.length(axis);
    } else if (coordinate > domain.bigEnd(axis)) {
      if (!geometry.isPeriodic(axis)) {
        return false;
      }
      coordinate -= domain.length(axis);
    }
    neighbor[axis] = coordinate;
  }
  return true;
}

int OwnerOf(std::array<int, 3> const& cell, amrex::BoxArray const& boxes,
            amrex::DistributionMapping const& mapping) {
  amrex::IntVect const index(AMREX_D_DECL(cell[0], cell[1], cell[2]));
  auto const intersections = boxes.intersections(amrex::Box(index, index));
  AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
      intersections.size() == 1,
      "Surfel volume neighbor must lie in one valid grid box.");
  return mapping[intersections.front().first];
}

std::vector<int> Scaled(std::vector<int> const& offsets, int stride) {
  std::vector<int> values(offsets.size() - 1);
  for (int rank = 0; rank < values.size(); ++rank) {
    values[rank] = stride * offsets[rank];
  }
  return values;
}

std::vector<int> Counts(std::vector<int> const& offsets, int stride) {
  std::vector<int> values(offsets.size() - 1);
  for (int rank = 0; rank < values.size(); ++rank) {
    values[rank] = stride * (offsets[rank + 1] - offsets[rank]);
  }
  return values;
}

} // namespace

SparseCellVolumes
ExchangeSurfelCellVolumes(std::vector<SurfelBoxData> const& local_boxes,
                          amrex::BoxArray const& boxes,
                          amrex::DistributionMapping const& mapping,
                          amrex::Geometry const& geometry) {
  int const ranks = amrex::ParallelDescriptor::NProcs();
  int const my_rank = amrex::ParallelDescriptor::MyProc();
  MPI_Comm const comm = amrex::ParallelDescriptor::Communicator();
  SparseCellVolumes known;
  for (auto const& box : local_boxes) {
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(mapping[box.box_id] == my_rank,
                                     "Surfel volume box has the wrong rank.");
    for (auto const& fluid : box.fluid_cells) {
      AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
          OwnerOf(fluid.cell, boxes, mapping) == my_rank,
          "Surfel fluid-cell volume must be stored by its valid-cell owner.");
      AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
          known.emplace(fluid.cell, fluid.volume).second,
          "Surfel fluid-cell volume must have a unique valid-cell owner.");
    }
  }

  std::vector<SparseCellVolumes> send_by_rank(ranks);
  for (auto const& [cell, volume] : known) {
    for (int q = 1; q < d3q19::ndir; ++q) {
      std::array<int, 3> neighbor{};
      if (!ShiftCell(cell, q, geometry, neighbor)) {
        continue;
      }
      int const owner = OwnerOf(neighbor, boxes, mapping);
      if (owner != my_rank) {
        send_by_rank[owner].emplace(cell, volume);
      }
    }
  }
  std::vector<int> send_offsets(ranks + 1);
  for (int rank = 0; rank < ranks; ++rank) {
    send_offsets[rank + 1] = send_offsets[rank] + send_by_rank[rank].size();
  }
  std::vector<int> send_cells(3 * send_offsets.back());
  std::vector<double> send_volumes(send_offsets.back());
  for (int rank = 0; rank < ranks; ++rank) {
    int index = send_offsets[rank];
    for (auto const& [cell, volume] : send_by_rank[rank]) {
      for (int axis = 0; axis < 3; ++axis) {
        send_cells[3 * index + axis] = cell[axis];
      }
      send_volumes[index++] = volume;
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
  std::vector<int> receive_cells(3 * receive_offsets.back());
  std::vector<double> receive_volumes(receive_offsets.back());
  auto const send_cell_counts = Counts(send_offsets, 3);
  auto const send_cell_offsets = Scaled(send_offsets, 3);
  auto const receive_cell_counts = Counts(receive_offsets, 3);
  auto const receive_cell_offsets = Scaled(receive_offsets, 3);
  MPI_Alltoallv(send_cells.data(), send_cell_counts.data(),
                send_cell_offsets.data(), MPI_INT, receive_cells.data(),
                receive_cell_counts.data(), receive_cell_offsets.data(),
                MPI_INT, comm);
  MPI_Alltoallv(send_volumes.data(), send_counts.data(), send_offsets.data(),
                MPI_DOUBLE, receive_volumes.data(), receive_counts.data(),
                receive_offsets.data(), MPI_DOUBLE, comm);
  for (int index = 0; index < receive_volumes.size(); ++index) {
    std::array<int, 3> const cell{receive_cells[3 * index],
                                  receive_cells[3 * index + 1],
                                  receive_cells[3 * index + 2]};
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
        known.emplace(cell, receive_volumes[index]).second,
        "Received Surfel volume must be absent from local valid cells.");
  }
  return known;
}

} // namespace lbm3d::ibm
