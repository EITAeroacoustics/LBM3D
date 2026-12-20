#include <AMReX_BLProfiler.H>
#include "ReflectedTargetRoutes.H"
#include <MpiProfile.H>

#include "MpiOffsets.H"
#include "SurfelGrid.H"

#include <D3Q19.H>

#include <AMReX.H>
#include <AMReX_BoxArray.H>
#include <AMReX_DistributionMapping.H>
#include <AMReX_Geometry.H>
#include <AMReX_GpuLaunch.H>
#include <AMReX_ParallelDescriptor.H>

#include <mpi.h>

#include <algorithm>
#include <limits>
#include <numeric>
#include <tuple>
#include <type_traits>
#include <utility>

namespace lbm3d::ibm {
namespace {

bool Before(ReflectedTargetRoute const& left,
            ReflectedTargetRoute const& right) {
  return std::tie(left.slot_cell, left.slot_component, left.source_cell,
                  left.incoming_direction, left.target_cell,
                  left.outgoing_direction) <
         std::tie(right.slot_cell, right.slot_component, right.source_cell,
                  right.incoming_direction, right.target_cell,
                  right.outgoing_direction);
}

ReflectedTargetRoute MakeRoute(case_io::CellIndex const& source_cell,
                               int incoming_direction,
                               case_io::TransportTargetData const& target,
                               int source_route_index, int source_rank,
                               amrex::Geometry const& geometry,
                               bool old_step_even) {
  ReflectedTargetRoute route;
  route.source_cell = source_cell;
  route.incoming_direction = incoming_direction;
  route.target_cell = target.target_cell;
  route.outgoing_direction = target.outgoing_direction;
  route.source_route_index = source_route_index;
  route.source_rank = source_rank;
  route.slot_cell = target.target_cell;
  if (old_step_even) {
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
        detail::ShiftCell(target.target_cell, target.outgoing_direction, -1,
                          geometry, route.slot_cell),
        "Reflected target even AA slot leaves the physical domain.");
  }
  route.slot_component = old_step_even
                             ? d3q19::opposite[target.outgoing_direction]
                             : target.outgoing_direction;
  return route;
}

} // namespace

using detail::MpiCounts;
using detail::MpiDisplacements;

ReflectedTargetRoutes::ReflectedTargetRoutes(
    std::vector<case_io::TransportSourceData> const& local_sources,
    amrex::BoxArray const& boxes, amrex::DistributionMapping const& mapping,
    amrex::Geometry const& geometry, bool old_step_even)
    : m_even(old_step_even) {
  static_assert(std::is_trivially_copyable_v<ReflectedTargetRoute>);
  int const ranks = amrex::ParallelDescriptor::NProcs();
  int const my_rank = amrex::ParallelDescriptor::MyProc();
  MPI_Comm const comm = amrex::ParallelDescriptor::Communicator();
  std::vector<std::vector<int>> by_rank(ranks);
  std::vector<case_io::TransportSourceData const*> sorted_sources;
  sorted_sources.reserve(local_sources.size());
  std::size_t route_count = 0;
  for (auto const& source : local_sources) {
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
        detail::OwnerOfCell(source.source_cell, boxes, mapping) == my_rank,
        "Reflected source must belong to its current MPI rank.");
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
        source.targets.size() <= std::size_t(std::numeric_limits<int>::max() /
                                             sizeof(ReflectedTargetRoute)) -
                                     route_count,
        "Too many reflected routes for MPI_Alltoallv.");
    route_count += source.targets.size();
    sorted_sources.push_back(&source);
  }
  std::sort(sorted_sources.begin(), sorted_sources.end(),
            [](auto const* left, auto const* right) {
              return std::tie(left->source_cell, left->incoming_direction) <
                     std::tie(right->source_cell, right->incoming_direction);
            });
  for (auto const* source : sorted_sources) {
    std::vector<case_io::TransportTargetData const*> sorted_targets;
    sorted_targets.reserve(source->targets.size());
    for (auto const& target : source->targets) {
      sorted_targets.push_back(&target);
    }
    std::sort(sorted_targets.begin(), sorted_targets.end(),
              [](auto const* left, auto const* right) {
                return std::tie(left->target_cell, left->outgoing_direction) <
                       std::tie(right->target_cell, right->outgoing_direction);
              });
    // Send one mass per (source, q, destination, outgoing q). The GPU
    // sums paths with that key after limiting each individual path.
    sorted_targets.erase(
        std::unique(sorted_targets.begin(), sorted_targets.end(),
                    [](auto const* left, auto const* right) {
                      return left->target_cell == right->target_cell &&
                             left->outgoing_direction ==
                                 right->outgoing_direction;
                    }),
        sorted_targets.end());
    for (auto const* target : sorted_targets) {
      int const index = static_cast<int>(m_source_routes.size());
      auto route = MakeRoute(source->source_cell, source->incoming_direction,
                             *target, index, my_rank, geometry, old_step_even);
      int const owner = detail::OwnerOfCell(route.slot_cell, boxes, mapping);
      m_source_routes.push_back(route);
      if (owner == my_rank) {
        m_local_indices.push_back(index);
      } else {
        by_rank[owner].push_back(index);
      }
    }
  }
  m_send_offsets.resize(ranks + 1);
  for (int rank = 0; rank < ranks; ++rank) {
    m_send_offsets[rank + 1] =
        m_send_offsets[rank] + static_cast<int>(by_rank[rank].size());
    m_send_indices.insert(m_send_indices.end(), by_rank[rank].begin(),
                          by_rank[rank].end());
  }
  std::vector<ReflectedTargetRoute> send_routes;
  send_routes.reserve(m_send_indices.size());
  for (int index : m_send_indices) {
    send_routes.push_back(m_source_routes[index]);
  }
  auto const outgoing_counts = MpiCounts(m_send_offsets, 1);
  std::vector<int> incoming_counts(ranks);
  BL_MPI_REQUIRE(MPI_Alltoall(outgoing_counts.data(), 1, MPI_INT,
                              incoming_counts.data(), 1, MPI_INT, comm));
  m_receive_offsets.resize(ranks + 1);
  for (int rank = 0; rank < ranks; ++rank) {
    std::size_t const next =
        std::size_t(m_receive_offsets[rank]) + incoming_counts[rank];
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
        next <= std::size_t(std::numeric_limits<int>::max() /
                            sizeof(ReflectedTargetRoute)),
        "Too many received reflected routes for MPI_Alltoallv.");
    m_receive_offsets[rank + 1] = static_cast<int>(next);
  }
  std::vector<ReflectedTargetRoute> receive_routes(m_receive_offsets.back());
  int const record_bytes = sizeof(ReflectedTargetRoute);
  auto const send_counts = MpiCounts(m_send_offsets, record_bytes);
  auto const send_displacements =
      MpiDisplacements(m_send_offsets, record_bytes);
  auto const receive_counts = MpiCounts(m_receive_offsets, record_bytes);
  auto const receive_displacements =
      MpiDisplacements(m_receive_offsets, record_bytes);
  BL_MPI_REQUIRE(MPI_Alltoallv(send_routes.data(), send_counts.data(),
                               send_displacements.data(), MPI_BYTE,
                               receive_routes.data(), receive_counts.data(),
                               receive_displacements.data(), MPI_BYTE, comm));
  m_target_routes.reserve(m_local_indices.size() + receive_routes.size());
  for (int index : m_local_indices) {
    m_target_routes.push_back(m_source_routes[index]);
  }
  for (int rank = 0; rank < ranks; ++rank) {
    for (int index = m_receive_offsets[rank];
         index < m_receive_offsets[rank + 1]; ++index) {
      AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
          receive_routes[index].source_rank == rank &&
              detail::OwnerOfCell(receive_routes[index].slot_cell, boxes,
                                  mapping) == my_rank,
          "Reflected route reached the wrong AA slot owner.");
      m_target_routes.push_back(receive_routes[index]);
    }
  }
  std::vector<int> sorted_indices(m_target_routes.size());
  std::iota(sorted_indices.begin(), sorted_indices.end(), 0);
  std::sort(sorted_indices.begin(), sorted_indices.end(),
            [&](int left, int right) {
              return Before(m_target_routes[left], m_target_routes[right]);
            });
  std::vector<ReflectedTargetRoute> sorted;
  sorted.reserve(m_target_routes.size());
  m_unsorted_to_sorted.resize(m_target_routes.size());
  for (std::size_t sorted_index = 0; sorted_index < sorted_indices.size();
       ++sorted_index) {
    int const index = sorted_indices[sorted_index];
    m_unsorted_to_sorted[index] = static_cast<int>(sorted_index);
    sorted.push_back(m_target_routes[index]);
  }
  m_target_routes = std::move(sorted);
  m_staging.Define(m_send_indices.size(), m_receive_offsets.back());
  // Invert the host scatter once. Nonnegative entries address local GPU
  // output, negative entries encode -(received index + 1). No reordering
  // of the FP64 sum within a target slot is permitted.
  for (int& index : sorted_indices) {
    if (std::size_t(index) < m_local_indices.size()) {
      index = m_local_indices[index];
    } else {
      index = -1 - (index - static_cast<int>(m_local_indices.size()));
    }
  }
  m_device_target_sources.resize(sorted_indices.size());
  m_device_send_indices.resize(m_send_indices.size());
  if (!sorted_indices.empty())
    amrex::Gpu::copy(amrex::Gpu::hostToDevice, sorted_indices.begin(),
                     sorted_indices.end(), m_device_target_sources.begin());
  if (!m_send_indices.empty())
    amrex::Gpu::copy(amrex::Gpu::hostToDevice, m_send_indices.begin(),
                     m_send_indices.end(), m_device_send_indices.begin());
  m_exchange.Define(m_send_offsets, m_receive_offsets);
  m_send_counts = MpiCounts(m_send_offsets, 1);
  m_receive_counts = MpiCounts(m_receive_offsets, 1);
}

void ReflectedTargetRoutes::ReleaseRouteRecords() {
  std::vector<double>().swap(m_target_masses);
  std::vector<ReflectedTargetRoute>().swap(m_source_routes);
  std::vector<ReflectedTargetRoute>().swap(m_target_routes);
}

std::vector<double> const&
ReflectedTargetRoutes::Route(double const* source_masses,
                             std::size_t source_count) {
  AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
      source_count == m_local_indices.size() + m_send_indices.size(),
      "Reflected route masses must match source route order.");
  for (std::size_t index = 0; index < m_send_indices.size(); ++index) {
    m_staging.send[index] = source_masses[m_send_indices[index]];
  }
  ExchangeMasses();
  m_target_masses.resize(m_unsorted_to_sorted.size());
  std::size_t position = 0;
  for (int index : m_local_indices) {
    m_target_masses[m_unsorted_to_sorted[position++]] = source_masses[index];
  }
  for (double mass : m_staging.receive) {
    m_target_masses[m_unsorted_to_sorted[position++]] = mass;
  }
  return m_target_masses;
}

void ReflectedTargetRoutes::ExchangeMasses() {
  BL_PROFILE("LBM.ReflectedTargetRoutes::ExchangeMasses");
  BL_MPI_REQUIRE(
      MPI_Alltoallv(m_staging.send.data(), m_send_counts.data(),
                    m_send_offsets.data(), MPI_DOUBLE, m_staging.receive.data(),
                    m_receive_counts.data(), m_receive_offsets.data(),
                    MPI_DOUBLE, amrex::ParallelDescriptor::Communicator()));
}

void ReflectedTargetRoutes::RouteDevice(
    amrex::Gpu::DeviceVector<double> const& source,
    amrex::Gpu::DeviceVector<double>& target) {
  BL_PROFILE("LBM.ReflectedTargetRoutes::RouteDevice");
  AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
      source.size() == m_local_indices.size() + m_send_indices.size() &&
          target.size() == m_device_target_sources.size(),
      "Device mass buffers must match the AA routing plan.");
  if (auto* stats = profile::current) {
    // AA slot ownership can change with parity. The legacy counter is
    // the maximum fan-out of either plan executed in this window.
    ++stats->route_calls;
    auto& calls = m_even ? stats->route_even_calls : stats->route_odd_calls;
    if (calls++ == 0) {
      auto& send =
          m_even ? stats->route_even_send_peers : stats->route_odd_send_peers;
      auto& recv =
          m_even ? stats->route_even_recv_peers : stats->route_odd_recv_peers;
      auto& peak =
          m_even ? stats->route_even_max_bytes : stats->route_odd_max_bytes;
      for (int count : m_send_counts) {
        send += count > 0;
        peak = std::max(peak, double(count) * sizeof(double));
      }
      for (int count : m_receive_counts)
        recv += count > 0;
      stats->route_send_peers = std::max(stats->route_send_peers, send);
    }
    (m_even ? stats->route_even_send_bytes : stats->route_odd_send_bytes) +=
        m_staging.send.size() * sizeof(double);
    (m_even ? stats->route_even_recv_bytes : stats->route_odd_recv_bytes) +=
        m_staging.receive.size() * sizeof(double);
    stats->routes += source.size();
    stats->route_send_bytes += m_staging.send.size() * sizeof(double);
    stats->route_recv_bytes += m_staging.receive.size() * sizeof(double);
    stats->route_d2h_bytes += m_staging.send.size() * sizeof(double);
    stats->route_h2d_bytes += m_staging.receive.size() * sizeof(double);
  }
  auto const phase = m_even ? &profile::Metrics::route_even_mpi_s
                            : &profile::Metrics::route_odd_mpi_s;
  {
    profile::HostTimer const timer(&profile::Metrics::route_mpi_s);
    profile::HostTimer const parity(phase);
    m_exchange.Begin(m_staging.receive.data());
  }
  auto const* masses = source.data();
  if (!m_staging.send.empty()) {
    auto const* indices = m_device_send_indices.data();
    auto* packed = m_staging.device.data();
    amrex::ParallelFor(static_cast<int>(m_staging.send.size()),
                       [=] AMREX_GPU_DEVICE(int index) noexcept {
                         packed[index] = masses[indices[index]];
                       });
    amrex::Gpu::copyAsync(amrex::Gpu::deviceToHost, m_staging.device.begin(),
                          m_staging.device.begin() + m_staging.send.size(),
                          m_staging.send.begin());
    amrex::Gpu::streamSynchronize();
  }
  {
    profile::HostTimer const timer(&profile::Metrics::route_mpi_s);
    profile::HostTimer const parity(phase);
    m_exchange.Finish(m_staging.send.data());
  }
  if (!m_staging.receive.empty()) {
    amrex::Gpu::copyAsync(amrex::Gpu::hostToDevice, m_staging.receive.begin(),
                          m_staging.receive.end(), m_staging.device.begin());
  }
  if (!target.empty()) {
    auto const* sources = m_device_target_sources.data();
    auto const* received = m_staging.device.data();
    auto* output = target.data();
    amrex::ParallelFor(static_cast<int>(target.size()),
                       [=] AMREX_GPU_DEVICE(int index) noexcept {
                         int const slot = sources[index];
                         output[index] =
                             slot >= 0 ? masses[slot] : received[-1 - slot];
                       });
  }
}

} // namespace lbm3d::ibm
