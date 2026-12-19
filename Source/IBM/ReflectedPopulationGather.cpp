#include "ReflectedPopulationGather.H"
#include <MpiProfile.H>

#include "MpiOffsets.H"
#include "SurfelGrid.H"
#include <D3Q19.H>
#include <PhysicalPopulations.H>

#include <AMReX.H>
#include <AMReX_GpuLaunch.H>
#include <AMReX_BoxArray.H>
#include <AMReX_DistributionMapping.H>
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

using DirectionSlot = ReflectedPopulationGather::DirectionSlot;

void AppendDirections(std::vector<DirectionSlot>& slots, int cell, int mask) {
  for (int q = 0; q < components; ++q)
    if (mask & (1 << q))
      slots.push_back({cell, q});
}

template <class T>
void UploadPlan(std::vector<T> const& plan,
                amrex::Gpu::DeviceVector<T>& device) {
  device.resize(plan.size());
  if (!plan.empty())
    amrex::Gpu::copy(amrex::Gpu::hostToDevice, plan.begin(), plan.end(),
                     device.begin());
}

} // namespace

using detail::MpiCounts;
using detail::MpiDisplacements;

ReflectedPopulationGather::ReflectedPopulationGather(
    DistributionFab const& distribution,
    std::vector<DirectionRequest> requested_values) {
  std::vector<int> cell_direction_masks;
  std::vector<std::size_t> local_positions, remote_positions;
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
      cell_direction_masks.push_back(0);
    }
    cell_direction_masks.back() |= 1 << request.direction;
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
      local_positions.push_back(index);
    } else {
      by_rank[owner].push_back(index);
    }
  }
  std::vector<int> outgoing_offsets(ranks + 1);
  for (int rank = 0; rank < ranks; ++rank) {
    outgoing_offsets[rank + 1] =
        outgoing_offsets[rank] + static_cast<int>(by_rank[rank].size());
    remote_positions.insert(remote_positions.end(), by_rank[rank].begin(),
                            by_rank[rank].end());
  }
  std::vector<int> send_cells(4 * remote_positions.size());
  for (std::size_t index = 0; index < remote_positions.size(); ++index) {
    std::size_t const position = remote_positions[index];
    CellIndex const& cell = m_cells[position];
    for (int axis = 0; axis < 3; ++axis) {
      send_cells[4 * index + axis] = cell[axis];
    }
    send_cells[4 * index + 3] = cell_direction_masks[position];
  }
  auto const outgoing_counts = MpiCounts(outgoing_offsets, 1);
  std::vector<int> incoming_counts(ranks);
  BL_MPI_REQUIRE(MPI_Alltoall(outgoing_counts.data(), 1, MPI_INT,
                              incoming_counts.data(), 1, MPI_INT, comm));
  std::vector<int> incoming_offsets(ranks + 1);
  for (int rank = 0; rank < ranks; ++rank) {
    std::size_t const next =
        std::size_t(incoming_offsets[rank]) + incoming_counts[rank];
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
        next <= std::size_t(std::numeric_limits<int>::max() / components),
        "Too many incoming reflected population samples for MPI_Alltoallv.");
    incoming_offsets[rank + 1] = static_cast<int>(next);
  }
  std::vector<int> receive_cells(4 * incoming_offsets.back());
  auto const send_counts = MpiCounts(outgoing_offsets, 4);
  auto const send_displacements = MpiDisplacements(outgoing_offsets, 4);
  auto const receive_counts = MpiCounts(incoming_offsets, 4);
  auto const receive_displacements = MpiDisplacements(incoming_offsets, 4);
  BL_MPI_REQUIRE(MPI_Alltoallv(send_cells.data(), send_counts.data(),
                               send_displacements.data(), MPI_INT,
                               receive_cells.data(), receive_counts.data(),
                               receive_displacements.data(), MPI_INT, comm));

  std::vector<CellIndex> sampled_cells;
  sampled_cells.reserve(local_positions.size() + incoming_offsets.back());
  for (std::size_t position : local_positions) {
    sampled_cells.push_back(m_cells[position]);
  }
  std::vector<CellIndex> incoming_cells;
  incoming_cells.reserve(incoming_offsets.back());
  for (int i = 0; i < incoming_offsets.back(); ++i) {
    CellIndex const cell{receive_cells[4 * i], receive_cells[4 * i + 1],
                         receive_cells[4 * i + 2]};
    incoming_cells.push_back(cell);
    sampled_cells.push_back(cell);
  }
  m_sampler = std::make_unique<PostCollisionCellSampler>(
      distribution, std::move(sampled_cells));
  std::map<CellIndex, int> indices;
  for (std::size_t i = 0; i < m_sampler->Cells().size(); ++i)
    indices.emplace(m_sampler->Cells()[i], static_cast<int>(i));
  std::vector<LocalCopy> local;
  for (auto position : local_positions)
    local.push_back(
        {indices.at(m_cells[position]), static_cast<int>(position)});

  // Expand the masks once in rank, request, then ascending direction order.
  // Both cell totals were bounded by INT_MAX / ndir before expansion.
  std::vector<DirectionSlot> pack, unpack;
  std::vector<int> send_offsets(ranks + 1), receive_offsets(ranks + 1);
  for (int rank = 0; rank < ranks; ++rank) {
    for (int i = incoming_offsets[rank]; i < incoming_offsets[rank + 1]; ++i)
      AppendDirections(pack, indices.at(incoming_cells[i]),
                       receive_cells[4 * i + 3]);
    for (int i = outgoing_offsets[rank]; i < outgoing_offsets[rank + 1]; ++i) {
      auto const position = remote_positions[i];
      AppendDirections(unpack, static_cast<int>(position),
                       cell_direction_masks[position]);
    }
    send_offsets[rank + 1] = static_cast<int>(pack.size());
    receive_offsets[rank + 1] = static_cast<int>(unpack.size());
  }
  m_send_counts = MpiCounts(send_offsets, 1);
  m_send_displacements = MpiDisplacements(send_offsets, 1);
  m_receive_counts = MpiCounts(receive_offsets, 1);
  m_receive_displacements = MpiDisplacements(receive_offsets, 1);
  UploadPlan(local, m_local);
  UploadPlan(pack, m_pack);
  UploadPlan(unpack, m_unpack);
  m_values.resize(m_cells.size());
  m_staging.Define(pack.size(), unpack.size());
}

amrex::Gpu::DeviceVector<PostCollisionCellValues> const&
ReflectedPopulationGather::Gather(PhysicalPopulationReader const& physical,
                                  amrex::Real tau) {
  auto const& sampled = m_sampler->Sample(physical, tau);
  auto const* source = sampled.data();
  auto* values = m_values.data();
  if (!m_pack.empty()) {
    auto const* slots = m_pack.data();
    auto* packed = m_staging.device.data();
    amrex::ParallelFor(
        static_cast<int>(m_pack.size()), [=] AMREX_GPU_DEVICE(int i) noexcept {
          packed[i] = source[slots[i].cell].populations[slots[i].direction];
        });
    amrex::Gpu::copyAsync(amrex::Gpu::deviceToHost, m_staging.device.begin(),
                          m_staging.device.begin() + m_staging.send.size(),
                          m_staging.send.begin());
    amrex::Gpu::streamSynchronize();
  }
  if (auto* stats = profile::current) {
    // Fixed routes: count nonempty peers once per profiling window.
    if (stats->sample_calls++ == 0)
      for (auto count : m_send_counts)
        stats->sample_send_peers += count > 0;
    stats->samples += sampled.size();
    stats->sample_send_bytes += m_staging.send.size() * sizeof(double);
    stats->sample_recv_bytes += m_staging.receive.size() * sizeof(double);
    stats->sample_d2h_bytes += m_staging.send.size() * sizeof(double);
    stats->sample_h2d_bytes += m_staging.receive.size() * sizeof(double);
  }
  // The local gather neither produces nor consumes MPI staging data. Queue
  // it after the send fence so it can run during the host exchange. Remote
  // slots are still unpacked afterwards on the same stream.
  if (!m_local.empty()) {
    auto const* local = m_local.data();
    amrex::ParallelFor(static_cast<int>(m_local.size()),
                       [=] AMREX_GPU_DEVICE(int i) noexcept {
                         values[local[i].target] = source[local[i].source];
                       });
  }
  // All ranks participate, including those with no local IBM sources.
  {
    profile::HostTimer const timer(&profile::Metrics::sample_mpi_s);
    BL_MPI_REQUIRE(MPI_Alltoallv(
        m_staging.send.data(), m_send_counts.data(),
        m_send_displacements.data(), MPI_DOUBLE, m_staging.receive.data(),
        m_receive_counts.data(), m_receive_displacements.data(), MPI_DOUBLE,
        amrex::ParallelDescriptor::Communicator()));
  }
  if (!m_unpack.empty()) {
    amrex::Gpu::copy(amrex::Gpu::hostToDevice, m_staging.receive.begin(),
                     m_staging.receive.end(), m_staging.device.begin());
    auto const* slots = m_unpack.data();
    auto const* received = m_staging.device.data();
    amrex::ParallelFor(static_cast<int>(m_unpack.size()),
                       [=] AMREX_GPU_DEVICE(int i) noexcept {
                         values[slots[i].cell].populations[slots[i].direction] =
                             received[i];
                       });
  }
  return m_values;
}

} // namespace lbm3d::ibm
