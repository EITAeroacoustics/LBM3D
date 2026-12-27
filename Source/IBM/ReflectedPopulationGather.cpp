#include "ReflectedPopulationGather.H"
#include <MpiProfile.H>

#include "MpiOffsets.H"
#include "CurvedWall.H"
#include <GridQuery.H>
#include <D3Q19.H>
#include <PhysicalPopulations.H>

#include <AMReX.H>
#include <AMReX_GpuLaunch.H>
#include <AMReX_BoxArray.H>
#include <AMReX_DistributionMapping.H>
#include <AMReX_ParallelDescriptor.H>

#include <algorithm>
#include <cstdint>
#include <limits>
#include <map>
#include <utility>

namespace lbm3d::ibm {
namespace {

constexpr int components = d3q19::ndir;

using DirectionSlot = ReflectedPopulationGather::DirectionSlot;

void AppendDirections(std::vector<DirectionSlot>& slots, int cell, int mask) {
  // Both consumer and export counts are bounded by INT_MAX / components.
  int const first = (cell < 0 ? -1 - cell : cell) * components;
  for (int q = 0; q < components; ++q)
    if (mask & (1 << q)) {
      int const index = first + q;
      slots.push_back(cell < 0 ? -1 - index : index);
    }
}

} // namespace

void ReflectedPopulationGather::DirectionMask::Add(int direction) {
  static_assert(components <= std::numeric_limits<int>::digits);
  AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
      direction >= 0 && direction < components,
      "Reflected population request has an invalid D3Q19 direction.");
  m_bits |= 1 << direction;
}

ReflectedPopulationGather::ReflectedPopulationGather(
    DistributionFab const& distribution,
    std::vector<DirectionRequest> requested_values, LocalValues local_values,
    Staging* workspace, std::vector<int>* cell_grids)
    : m_workspace(workspace) {
  // Each record carries the global grid, low/high words of the valid-box
  // offset, the union of directions, and the even subset.
  static_assert(std::numeric_limits<unsigned int>::digits == 32);
  constexpr int width = 5;
  std::vector<int> remote_positions;
  std::sort(requested_values.begin(), requested_values.end(),
            [](DirectionRequest const& left, DirectionRequest const& right) {
              return left.cell < right.cell;
            });
  // Production requests are unique. Only standalone callers may need
  // duplicate masks merged. Compact in place without replaying unique rows.
  auto end = requested_values.begin();
  for (auto it = requested_values.begin(); it != requested_values.end(); ++it) {
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
        it->all.Bits() != 0, "Reflected population request has no directions.");
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
        (it->even.Bits() & ~it->all.Bits()) == 0,
        "Even reflected directions must be a subset of all directions.");
    if (end != requested_values.begin() && end[-1].cell == it->cell) {
      end[-1].all.Merge(it->all);
      end[-1].even.Merge(it->even);
    } else {
      if (end != it)
        *end = *it;
      ++end;
    }
  }
  if (end != requested_values.end()) {
    requested_values.erase(end, requested_values.end());
    requested_values.shrink_to_fit();
  }
  int const ranks = amrex::ParallelDescriptor::NProcs();
  int const my_rank = amrex::ParallelDescriptor::MyProc();
  auto const& boxes = distribution.boxArray();
  auto const& mapping = distribution.DistributionMap();
  AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
      requested_values.size() <=
          std::size_t(std::numeric_limits<int>::max() / components),
      "Too many reflected population samples for MPI_Alltoallv.");

  // Replay the routed grids during binding, including standalone calls.
  std::vector<int> scratch_grids;
  auto& grids = cell_grids ? *cell_grids : scratch_grids;
  grids.clear();
  grids.reserve(requested_values.size());
  grid::CellLookup lookup(boxes);
  detail::RankedRecords<int> remote;
  for (std::size_t index = 0; index < requested_values.size(); ++index) {
    auto const& request = requested_values[index];
    int const grid = lookup.Find(request.cell);
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(grid >= 0,
                                     "Cell outside the valid grid layout.");
    grids.push_back(grid);
    int const owner = mapping[grid];
    if (owner != my_rank)
      remote.emplace_back(owner, static_cast<int>(index));
  }
  auto const outgoing_offsets =
      detail::GroupByRank(std::move(remote), remote_positions, components);
  bool shared_phase = true;
  std::vector<int> send_cells(width * remote_positions.size());
  for (std::size_t index = 0; index < remote_positions.size(); ++index) {
    std::size_t const position = remote_positions[index];
    auto const& request = requested_values[position];
    int const grid = grids[position];
    std::uint64_t const offset =
        boxes[grid].index(amrex::IntVect(request.cell));
    send_cells[width * index] = grid;
    send_cells[width * index + 1] = static_cast<int>(offset & 0xffffffffULL);
    send_cells[width * index + 2] = static_cast<int>(offset >> 32);
    send_cells[width * index + 3] = request.all.Bits();
    send_cells[width * index + 4] = request.even.Bits();
    shared_phase &= request.all.Bits() == request.even.Bits();
  }
  static_assert(width <= components);
  auto const incoming_offsets = detail::ReceiveOffsets(
      outgoing_offsets, components,
      "Too many incoming reflected population samples for MPI_Alltoallv.");
  auto receive_cells = detail::ExchangePayload<width>(
      send_cells, outgoing_offsets, incoming_offsets);

  std::vector<int>().swap(send_cells);
  // One slot per sampled cell, even when several peers request the same
  // directions. Local and imported rows have disjoint writers.
  using Destination = PostCollisionCellSampler::Destination;
  std::map<CellIndex, Destination> incoming;
  int exports = 0;
  for (int i = 0; i < incoming_offsets.back(); ++i) {
    auto* record = receive_cells.data() + width * i;
    int const grid = record[0];
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
        grid >= 0 && grid < boxes.size() && mapping[grid] == my_rank,
        "Reflected population request routed to an invalid or nonlocal grid.");
    auto const box = boxes[grid];
    auto const offset = (static_cast<std::uint64_t>(record[2]) << 32) |
                        static_cast<std::uint32_t>(record[1]);
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
        offset < static_cast<std::uint64_t>(box.numPts()),
        "Reflected population request outside its valid box.");
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
        record[3] > 0 && record[3] < (1 << components) &&
            (record[4] & ~record[3]) == 0,
        "Invalid reflected population direction masks.");
    shared_phase &= record[3] == record[4];
    auto const iv = box.atOffset(static_cast<amrex::Long>(offset));
    CellIndex const cell{iv[0], iv[1], iv[2]};
    auto const [it, inserted] =
        incoming.try_emplace(cell, Destination{exports, 0, grid});
    if (inserted) {
      auto const row =
          std::lower_bound(requested_values.begin(), requested_values.end(),
                           cell, [](auto const& request, auto const& key) {
                             return request.cell < key;
                           });
      if (row != requested_values.end() && row->cell == cell) {
        auto const index = row - requested_values.begin();
        AMREX_ALWAYS_ASSERT(grids[index] == grid);
        it->second.slot = -1 - static_cast<int>(index);
      } else {
        ++exports;
      }
    }
    AMREX_ALWAYS_ASSERT(it->second.grid == grid);
    it->second.directions |= record[3];
    // Reuse the consumed grid word for the signed slot of both phases.
    record[0] = it->second.slot;
  }

  // Merge the local subsequence with peer requests in cell order. Only
  // incoming cells need a tree node. Keep export IDs in first-seen order.
  auto next =
      [&, i = std::size_t{0},
       it = incoming.cbegin()]() mutable -> std::pair<CellIndex, Destination> {
    while (i < grids.size() && mapping[grids[i]] != my_rank)
      ++i;
    if (it != incoming.end() &&
        (i == grids.size() || it->first < requested_values[i].cell))
      return *it++;
    AMREX_ALWAYS_ASSERT(i < grids.size());
    auto const index = i++;
    auto const& request = requested_values[index];
    int directions = local_values == LocalValues::All ? (1 << components) - 1
                                                      : request.all.Bits();
    if (it != incoming.end() && it->first == request.cell)
      directions |= (it++)->second.directions;
    return {request.cell, Destination{-1 - static_cast<int>(index), directions,
                                      grids[index]}};
  };
  auto const count = grids.size() - remote_positions.size() + exports;
  m_sampler = std::make_unique<PostCollisionCellSampler>(distribution, count,
                                                         exports, next);
  decltype(incoming)().swap(incoming);
  std::vector<int>().swap(scratch_grids);
  m_shared_phase = shared_phase;
  // Expand the masks once in rank, request, then ascending direction order.
  // Both cell totals were bounded by INT_MAX / ndir before expansion.
  auto build = [&](Plan& plan, int phase) {
    std::vector<DirectionSlot> pack, unpack;
    std::vector<int> send_offsets(ranks + 1), receive_offsets(ranks + 1);
    for (int rank = 0; rank < ranks; ++rank) {
      for (int i = incoming_offsets[rank]; i < incoming_offsets[rank + 1]; ++i)
        AppendDirections(pack, receive_cells[width * i],
                         receive_cells[width * i + 3 + phase]);
      for (int i = outgoing_offsets[rank]; i < outgoing_offsets[rank + 1];
           ++i) {
        int const position = remote_positions[i];
        auto const& request = requested_values[position];
        AppendDirections(unpack, position,
                         phase ? request.even.Bits() : request.all.Bits());
      }
      send_offsets[rank + 1] = static_cast<int>(pack.size());
      receive_offsets[rank + 1] = static_cast<int>(unpack.size());
    }
    plan.exchange.Define(send_offsets, receive_offsets, Workspace());
    plan.pack.Upload(pack);
    plan.unpack.Upload(unpack);
  };
  build(m_odd, 0);
  if (!m_shared_phase)
    build(m_even, 1);
  // Only the sorted cells survive binding. Defer their allocation until the
  // owner map and the temporary direction lists have been released.
  m_cells.reserve(requested_values.size());
  for (auto const& request : requested_values)
    m_cells.push_back(request.cell);
  m_values.resize(m_cells.size(), amrex::GrowthStrategy::Exact);
}

amrex::Gpu::DeviceVector<PostCollisionCellValues> const&
ReflectedPopulationGather::Gather(PhysicalPopulationReader const& physical,
                                  amrex::Real tau, bool old_step_even,
                                  detail::CurvedWall* wall) {
  auto& buffers = Workspace();
  auto& plan = old_step_even && !m_shared_phase ? m_even : m_odd;
  {
    profile::HostTimer const timer(&profile::Metrics::sample_mpi_s);
    plan.exchange.Begin(buffers.receive.data());
  }
  auto* values = m_values.data();
  auto const& exports = m_sampler->Sample(physical, tau, &m_values);
  // A wall cell is always locally requested. Its canonical sample is
  // shared by local routes and every remote gradient and target request.
  if (wall)
    wall->Collide(physical, tau, values);
  auto const* source = exports.data();
  detail::ReflectedExchange::Pack(
      plan.pack, buffers,
      [=] AMREX_GPU_DEVICE(DirectionSlot slot) noexcept -> double {
        auto const* rows = slot < 0 ? values : source;
        int const index = slot < 0 ? -1 - slot : slot;
        return rows[index / components].populations[index % components];
      });
  if (auto* stats = profile::current) {
    ++stats->sample_calls;
    stats->sample_send_peers =
        std::max(stats->sample_send_peers, double(plan.exchange.SendPeers()));
    stats->ibm_sample_storage_bytes =
        (exports.size() + m_values.size()) * sizeof(PostCollisionCellValues);
    stats->ibm_slot_storage_bytes = (m_even.pack.size() + m_even.unpack.size() +
                                     m_odd.pack.size() + m_odd.unpack.size()) *
                                    sizeof(DirectionSlot);
    stats->samples += m_sampler->SampleCount();
    if (old_step_even)
      stats->sample_even_send_bytes += plan.pack.size() * sizeof(double);
    stats->sample_send_bytes += plan.pack.size() * sizeof(double);
    stats->sample_recv_bytes += plan.unpack.size() * sizeof(double);
    stats->sample_d2h_bytes += plan.pack.size() * sizeof(double);
    stats->sample_h2d_bytes += plan.unpack.size() * sizeof(double);
  }
  {
    profile::HostTimer const timer(&profile::Metrics::sample_mpi_s);
    plan.exchange.Finish(buffers.send.data());
  }
  if (!plan.unpack.empty()) {
    amrex::Gpu::copy(amrex::Gpu::hostToDevice, buffers.receive.begin(),
                     buffers.receive.begin() + plan.unpack.size(),
                     buffers.device.begin());
    auto const* received = buffers.device.data();
    plan.unpack.Submit([=] AMREX_GPU_DEVICE(DirectionSlot index,
                                            int i) noexcept {
      values[index / components].populations[index % components] = received[i];
    });
  }
  return m_values;
}

} // namespace lbm3d::ibm
