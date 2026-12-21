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
  // Exchange the union and the even subset in the same setup message.
  constexpr int width = 5;
  std::vector<std::array<int, 2>> masks;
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
      masks.push_back({});
    }
    masks.back()[0] |= 1 << request.direction;
    if (!request.odd_only)
      masks.back()[1] |= 1 << request.direction;
  }
  // Only the compact cell masks are needed during the MPI plan exchange.
  decltype(requested_values)().swap(requested_values);
  int const ranks = amrex::ParallelDescriptor::NProcs();
  int const my_rank = amrex::ParallelDescriptor::MyProc();
  MPI_Comm const comm = amrex::ParallelDescriptor::Communicator();
  auto const& boxes = distribution.boxArray();
  auto const& mapping = distribution.DistributionMap();
  AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
      m_cells.size() <=
          std::size_t(std::numeric_limits<int>::max() / components),
      "Too many reflected population samples for MPI_Alltoallv.");

  grid::CellLookup lookup(boxes);
  std::vector<std::vector<std::size_t>> by_rank(ranks);
  for (std::size_t index = 0; index < m_cells.size(); ++index) {
    int const owner = lookup.Owner(m_cells[index], mapping);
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
  std::vector<int> send_cells(width * remote_positions.size());
  for (std::size_t index = 0; index < remote_positions.size(); ++index) {
    std::size_t const position = remote_positions[index];
    CellIndex const& cell = m_cells[position];
    for (int axis = 0; axis < 3; ++axis) {
      send_cells[width * index + axis] = cell[axis];
    }
    send_cells[width * index + 3] = masks[position][0];
    send_cells[width * index + 4] = masks[position][1];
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
  std::vector<int> receive_cells(width * incoming_offsets.back());
  auto const send_counts = MpiCounts(outgoing_offsets, width);
  auto const send_displacements = MpiDisplacements(outgoing_offsets, width);
  auto const receive_counts = MpiCounts(incoming_offsets, width);
  auto const receive_displacements = MpiDisplacements(incoming_offsets, width);
  BL_MPI_REQUIRE(MPI_Alltoallv(send_cells.data(), send_counts.data(),
                               send_displacements.data(), MPI_INT,
                               receive_cells.data(), receive_counts.data(),
                               receive_displacements.data(), MPI_INT, comm));

  // One slot per sampled cell, even when several peers request the same
  // directions. Local and imported rows have disjoint writers.
  PostCollisionCellSampler::Slots indices;
  for (auto position : local_positions)
    indices.emplace(m_cells[position], -1 - static_cast<int>(position));
  std::vector<int> incoming_slots;
  incoming_slots.reserve(incoming_offsets.back());
  int exports = 0;
  for (int i = 0; i < incoming_offsets.back(); ++i) {
    CellIndex const cell{receive_cells[width * i], receive_cells[width * i + 1],
                         receive_cells[width * i + 2]};
    auto const [it, inserted] = indices.emplace(cell, exports);
    exports += inserted;
    incoming_slots.push_back(it->second);
  }
  m_sampler = std::make_unique<PostCollisionCellSampler>(distribution, indices,
                                                         exports);

  // Expand the masks once in rank, request, then ascending direction order.
  // Both cell totals were bounded by INT_MAX / ndir before expansion.
  auto build = [&](Plan& plan, int phase) {
    std::vector<DirectionSlot> pack, unpack;
    std::vector<int> send_offsets(ranks + 1), receive_offsets(ranks + 1);
    for (int rank = 0; rank < ranks; ++rank) {
      for (int i = incoming_offsets[rank]; i < incoming_offsets[rank + 1]; ++i)
        AppendDirections(pack, incoming_slots[i],
                         receive_cells[width * i + 3 + phase]);
      for (int i = outgoing_offsets[rank]; i < outgoing_offsets[rank + 1];
           ++i) {
        auto const position = remote_positions[i];
        AppendDirections(unpack, static_cast<int>(position),
                         masks[position][phase]);
      }
      send_offsets[rank + 1] = static_cast<int>(pack.size());
      receive_offsets[rank + 1] = static_cast<int>(unpack.size());
    }
    plan.exchange.Define(send_offsets, receive_offsets);
    UploadPlan(pack, plan.pack);
    UploadPlan(unpack, plan.unpack);
  };
  build(m_odd, 0);
  build(m_even, 1);
  m_values.resize(m_cells.size());
  m_staging.Define(m_odd.pack.size(), m_odd.unpack.size());
}

amrex::Gpu::DeviceVector<PostCollisionCellValues> const&
ReflectedPopulationGather::Gather(PhysicalPopulationReader const& physical,
                                  amrex::Real tau, bool old_step_even) {
  auto& plan = old_step_even ? m_even : m_odd;
  {
    profile::HostTimer const timer(&profile::Metrics::sample_mpi_s);
    plan.exchange.Begin(m_staging.receive.data());
  }
  auto* values = m_values.data();
  auto const& exports = m_sampler->Sample(physical, tau, &m_values);
  if (!plan.pack.empty()) {
    auto const* source = exports.data();
    auto const* slots = plan.pack.data();
    auto* packed = m_staging.device.data();
    amrex::ParallelFor(static_cast<int>(plan.pack.size()),
                       [=] AMREX_GPU_DEVICE(int i) noexcept {
                         int const slot = slots[i].cell;
                         auto const& row =
                             slot < 0 ? values[-1 - slot] : source[slot];
                         packed[i] = row.populations[slots[i].direction];
                       });
    amrex::Gpu::copyAsync(amrex::Gpu::deviceToHost, m_staging.device.begin(),
                          m_staging.device.begin() + plan.pack.size(),
                          m_staging.send.begin());
    amrex::Gpu::streamSynchronize();
  }
  if (auto* stats = profile::current) {
    ++stats->sample_calls;
    stats->sample_send_peers =
        std::max(stats->sample_send_peers, double(plan.exchange.SendPeers()));
    stats->ibm_sample_storage_bytes =
        (exports.size() + m_values.size()) * sizeof(PostCollisionCellValues);
    stats->ibm_slot_storage_bytes = (m_even.pack.size() + m_even.unpack.size() +
                                     m_odd.pack.size() + m_odd.unpack.size()) *
                                    sizeof(DirectionSlot);
    stats->samples += m_sampler->Cells().size();
    if (old_step_even)
      stats->sample_even_send_bytes += plan.pack.size() * sizeof(double);
    stats->sample_send_bytes += plan.pack.size() * sizeof(double);
    stats->sample_recv_bytes += plan.unpack.size() * sizeof(double);
    stats->sample_d2h_bytes += plan.pack.size() * sizeof(double);
    stats->sample_h2d_bytes += plan.unpack.size() * sizeof(double);
  }
  {
    profile::HostTimer const timer(&profile::Metrics::sample_mpi_s);
    plan.exchange.Finish(m_staging.send.data());
  }
  if (!plan.unpack.empty()) {
    amrex::Gpu::copy(amrex::Gpu::hostToDevice, m_staging.receive.begin(),
                     m_staging.receive.begin() + plan.unpack.size(),
                     m_staging.device.begin());
    auto const* slots = plan.unpack.data();
    auto const* received = m_staging.device.data();
    amrex::ParallelFor(static_cast<int>(plan.unpack.size()),
                       [=] AMREX_GPU_DEVICE(int i) noexcept {
                         values[slots[i].cell].populations[slots[i].direction] =
                             received[i];
                       });
  }
  return m_values;
}

} // namespace lbm3d::ibm
