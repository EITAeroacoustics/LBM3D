#include "ReflectedPopulationGather.H"

#include "SurfelGrid.H"
#include <D3Q19.H>
#include <PhysicalPopulations.H>

#include <AMReX.H>
#include <AMReX_ParallelDescriptor.H>

#include <mpi.h>

#include <algorithm>
#include <limits>
#include <map>
#include <tuple>
#include <utility>

namespace lbm3d::ibm {
namespace {

constexpr int components = d3q19::ndir;

int DirectionCount(int mask) {
  int count = 0;
  for (int q = 0; q < components; ++q) {
    count += (mask & (1 << q)) != 0;
  }
  return count;
}

std::vector<int> Counts(std::vector<int> const& offsets, int stride) {
  std::vector<int> counts(offsets.size() - 1);
  for (std::size_t rank = 0; rank < counts.size(); ++rank) {
    counts[rank] = stride * (offsets[rank + 1] - offsets[rank]);
  }
  return counts;
}

std::vector<int> Displacements(std::vector<int> const& offsets, int stride) {
  std::vector<int> displacements(offsets.size() - 1);
  for (std::size_t rank = 0; rank < displacements.size(); ++rank) {
    displacements[rank] = stride * offsets[rank];
  }
  return displacements;
}

} // namespace

ReflectedPopulationGather::ReflectedPopulationGather(
    DistributionFab const& distribution,
    std::vector<DirectionRequest> requested_values) {
  std::sort(requested_values.begin(), requested_values.end(),
            [](DirectionRequest const& left, DirectionRequest const& right) {
              return std::tie(left.cell, left.direction) <
                     std::tie(right.cell, right.direction);
            });
  for (auto const& request : requested_values) {
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
        request.direction >= 0 && request.direction < components,
        "Reflected population request has an invalid D3Q19 direction.");
    if (m_cells.empty() || m_cells.back() != request.cell) {
      m_cells.push_back(request.cell);
      m_cell_direction_masks.push_back(0);
    }
    m_cell_direction_masks.back() |= 1 << request.direction;
  }
  int const ranks = amrex::ParallelDescriptor::NProcs();
  int const my_rank = amrex::ParallelDescriptor::MyProc();
  MPI_Comm const comm = amrex::ParallelDescriptor::Communicator();
  auto const& boxes = distribution.boxArray();
  auto const& mapping = distribution.DistributionMap();
  AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
      m_cells.size() <=
          std::size_t(std::numeric_limits<int>::max() / components),
      "Too many reflected population samples for MPI_Alltoallv.");

  std::vector<std::vector<std::size_t>> by_rank(ranks);
  for (std::size_t index = 0; index < m_cells.size(); ++index) {
    int const owner = detail::OwnerOfCell(m_cells[index], boxes, mapping);
    if (owner == my_rank) {
      m_local_positions.push_back(index);
    } else {
      by_rank[owner].push_back(index);
    }
  }
  m_outgoing_offsets.resize(ranks + 1);
  for (int rank = 0; rank < ranks; ++rank) {
    m_outgoing_offsets[rank + 1] =
        m_outgoing_offsets[rank] + static_cast<int>(by_rank[rank].size());
    m_remote_positions.insert(m_remote_positions.end(), by_rank[rank].begin(),
                              by_rank[rank].end());
  }
  std::vector<int> send_cells(4 * m_remote_positions.size());
  for (std::size_t index = 0; index < m_remote_positions.size(); ++index) {
    std::size_t const position = m_remote_positions[index];
    CellIndex const& cell = m_cells[position];
    for (int axis = 0; axis < 3; ++axis) {
      send_cells[4 * index + axis] = cell[axis];
    }
    send_cells[4 * index + 3] = m_cell_direction_masks[position];
  }
  auto const outgoing_counts = Counts(m_outgoing_offsets, 1);
  std::vector<int> incoming_counts(ranks);
  BL_MPI_REQUIRE(MPI_Alltoall(outgoing_counts.data(), 1, MPI_INT,
                              incoming_counts.data(), 1, MPI_INT, comm));
  m_incoming_offsets.resize(ranks + 1);
  for (int rank = 0; rank < ranks; ++rank) {
    std::size_t const next =
        std::size_t(m_incoming_offsets[rank]) + incoming_counts[rank];
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
        next <= std::size_t(std::numeric_limits<int>::max() / components),
        "Too many incoming reflected population samples for MPI_Alltoallv.");
    m_incoming_offsets[rank + 1] = static_cast<int>(next);
  }
  std::vector<int> receive_cells(4 * m_incoming_offsets.back());
  auto const send_counts = Counts(m_outgoing_offsets, 4);
  auto const send_displacements = Displacements(m_outgoing_offsets, 4);
  auto const receive_counts = Counts(m_incoming_offsets, 4);
  auto const receive_displacements = Displacements(m_incoming_offsets, 4);
  BL_MPI_REQUIRE(MPI_Alltoallv(send_cells.data(), send_counts.data(),
                               send_displacements.data(), MPI_INT,
                               receive_cells.data(), receive_counts.data(),
                               receive_displacements.data(), MPI_INT, comm));

  std::vector<CellIndex> sampled_cells;
  sampled_cells.reserve(m_local_positions.size() + m_incoming_offsets.back());
  for (std::size_t position : m_local_positions) {
    sampled_cells.push_back(m_cells[position]);
  }
  std::vector<CellIndex> incoming_cells(m_incoming_offsets.back());
  for (std::size_t index = 0; index < incoming_cells.size(); ++index) {
    CellIndex const cell{receive_cells[4 * index], receive_cells[4 * index + 1],
                         receive_cells[4 * index + 2]};
    incoming_cells[index] = cell;
    m_incoming_direction_masks.push_back(receive_cells[4 * index + 3]);
    sampled_cells.push_back(cell);
  }
  m_sampler = std::make_unique<PostCollisionCellSampler>(
      distribution, std::move(sampled_cells));
  std::map<CellIndex, std::size_t> sample_indices;
  for (std::size_t index = 0; index < m_sampler->Cells().size(); ++index) {
    sample_indices.emplace(m_sampler->Cells()[index], index);
  }
  for (std::size_t position : m_local_positions) {
    m_local_sample_indices.push_back(sample_indices.at(m_cells[position]));
  }
  for (CellIndex const& cell : incoming_cells) {
    m_incoming_sample_indices.push_back(sample_indices.at(cell));
  }
  m_local_values.resize(m_sampler->Cells().size());
  m_values.resize(m_cells.size());
  m_send_value_offsets.push_back(0);
  for (int mask : m_incoming_direction_masks) {
    m_send_value_offsets.push_back(m_send_value_offsets.back() +
                                   DirectionCount(mask));
  }
  m_receive_value_offsets.push_back(0);
  for (std::size_t position : m_remote_positions) {
    m_receive_value_offsets.push_back(
        m_receive_value_offsets.back() +
        DirectionCount(m_cell_direction_masks[position]));
  }
  m_send_values.resize(m_send_value_offsets.back());
  m_receive_values.resize(m_receive_value_offsets.back());
  m_send_counts.resize(ranks);
  m_send_displacements.resize(ranks);
  m_receive_counts.resize(ranks);
  m_receive_displacements.resize(ranks);
  for (int rank = 0; rank < ranks; ++rank) {
    m_send_displacements[rank] = m_send_value_offsets[m_incoming_offsets[rank]];
    m_send_counts[rank] = m_send_value_offsets[m_incoming_offsets[rank + 1]] -
                          m_send_displacements[rank];
    m_receive_displacements[rank] =
        m_receive_value_offsets[m_outgoing_offsets[rank]];
    m_receive_counts[rank] =
        m_receive_value_offsets[m_outgoing_offsets[rank + 1]] -
        m_receive_displacements[rank];
  }
}

std::vector<PostCollisionCellValues> const&
ReflectedPopulationGather::Gather(PhysicalPopulationReader const& physical,
                                  amrex::Real tau) {
  m_sampler->Sample(physical, tau, m_local_values);
  for (std::size_t index = 0; index < m_local_positions.size(); ++index) {
    m_values[m_local_positions[index]] =
        m_local_values[m_local_sample_indices[index]];
  }
  for (std::size_t index = 0; index < m_incoming_sample_indices.size();
       ++index) {
    auto const& populations =
        m_local_values[m_incoming_sample_indices[index]].populations;
    int offset = m_send_value_offsets[index];
    int const mask = m_incoming_direction_masks[index];
    for (int q = 0; q < components; ++q) {
      if (mask & (1 << q)) {
        m_send_values[offset++] = populations[q];
      }
    }
  }
  BL_MPI_REQUIRE(MPI_Alltoallv(m_send_values.data(), m_send_counts.data(),
                               m_send_displacements.data(), MPI_DOUBLE,
                               m_receive_values.data(), m_receive_counts.data(),
                               m_receive_displacements.data(), MPI_DOUBLE,
                               amrex::ParallelDescriptor::Communicator()));
  for (std::size_t index = 0; index < m_remote_positions.size(); ++index) {
    auto& populations = m_values[m_remote_positions[index]].populations;
    int offset = m_receive_value_offsets[index];
    int const mask = m_cell_direction_masks[m_remote_positions[index]];
    for (int q = 0; q < components; ++q) {
      if (mask & (1 << q)) {
        populations[q] = m_receive_values[offset++];
      }
    }
  }
  return m_values;
}

} // namespace lbm3d::ibm
