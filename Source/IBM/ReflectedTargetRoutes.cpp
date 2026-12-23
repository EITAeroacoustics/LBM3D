#include <DeviceTable.H>
#include <GridQuery.H>
#include <AMReX_BLProfiler.H>
#include "ReflectedTargetRoutes.H"
#include <MpiProfile.H>

#include "MpiOffsets.H"
#include <LatticeShift.H>

#include <D3Q19.H>

#include <AMReX.H>
#include <AMReX_BoxArray.H>
#include <AMReX_DistributionMapping.H>
#include <AMReX_Geometry.H>
#include <AMReX_GpuLaunch.H>
#include <AMReX_ParallelDescriptor.H>

#include <algorithm>
#include <limits>
#include <tuple>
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

bool SourceBefore(case_io::TransportSourceData const& a,
                  case_io::TransportSourceData const& b) {
  return std::tie(a.source_cell, a.incoming_direction) <
         std::tie(b.source_cell, b.incoming_direction);
}

bool TargetBefore(case_io::TransportTargetData const& a,
                  case_io::TransportTargetData const& b) {
  return std::tie(a.target_cell, a.outgoing_direction) <
         std::tie(b.target_cell, b.outgoing_direction);
}

// The correction supplies ordered records. Standalone plans may borrow
// unsorted input, so sort references only in that case.
template <class T, class Less, class Visit>
void ForEachOrdered(std::vector<T> const& records, Less less, Visit visit) {
  if (std::is_sorted(records.begin(), records.end(), less)) {
    for (auto const& record : records)
      visit(record);
    return;
  }
  std::vector<T const*> order;
  order.reserve(records.size());
  for (auto const& record : records)
    order.push_back(&record);
  std::sort(order.begin(), order.end(),
            [less](auto* a, auto* b) { return less(*a, *b); });
  for (auto* record : order)
    visit(*record);
}

std::vector<ReflectedTargetRoute>
CanonicalRoutes(std::vector<case_io::TransportSourceData> const& local_sources,
                amrex::BoxArray const& boxes,
                amrex::DistributionMapping const& mapping) {
  std::vector<ReflectedTargetRoute> routes;
  int const my_rank = amrex::ParallelDescriptor::MyProc();
  grid::CellLookup lookup(boxes);
  std::size_t route_count = 0;
  for (auto const& source : local_sources) {
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
        lookup.Owner(source.source_cell, mapping) == my_rank,
        "Reflected source must belong to its current MPI rank.");
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
        source.targets.size() <=
            std::size_t(std::numeric_limits<int>::max()) - route_count,
        "Too many reflected paths for GPU indices.");
    route_count += source.targets.size();
  }
  ForEachOrdered(local_sources, SourceBefore, [&](auto const& source) {
    // One mass per key. The GPU still limits each physical path separately.
    case_io::TransportTargetData const* previous = nullptr;
    ForEachOrdered(source.targets, TargetBefore, [&](auto const& target) {
      if (previous && !TargetBefore(*previous, target))
        return;
      previous = &target;
      int const index = static_cast<int>(routes.size());
      auto& route = routes.emplace_back();
      route.source_cell = source.source_cell;
      route.incoming_direction = source.incoming_direction;
      route.target_cell = target.target_cell;
      route.outgoing_direction = target.outgoing_direction;
      route.source_route_index = index;
      route.source_rank = my_rank;
    });
  });
  return routes;
}

} // namespace

void detail::OrderReflectedSources(
    std::vector<case_io::TransportSourceData>& sources) {
  if (!std::is_sorted(sources.begin(), sources.end(), SourceBefore))
    std::sort(sources.begin(), sources.end(), SourceBefore);
  for (auto& source : sources) {
    auto& paths = source.targets;
    if (!std::is_sorted(paths.begin(), paths.end(), TargetBefore))
      std::stable_sort(paths.begin(), paths.end(), TargetBefore);
  }
}

bool ReflectedSlot(case_io::CellIndex const& target, int q,
                   amrex::Geometry const& geometry, bool even,
                   case_io::CellIndex& cell, int& component) {
  cell = target;
  component = even ? d3q19::opposite[q] : q;
  return !even || ShiftCell(target, q, -1, geometry, cell);
}

ReflectedTargetRoutes::ReflectedTargetRoutes(
    std::vector<case_io::TransportSourceData> const& local_sources,
    amrex::BoxArray const& boxes, amrex::DistributionMapping const& mapping,
    amrex::Geometry const& geometry, bool old_step_even, Staging* workspace)
    : m_even(old_step_even), m_workspace(workspace),
      m_source_routes(CanonicalRoutes(local_sources, boxes, mapping)) {
  BindSlots(boxes, mapping, geometry);
}

ReflectedTargetRoutes::ReflectedTargetRoutes(
    ReflectedTargetRoutes const& first, amrex::BoxArray const& boxes,
    amrex::DistributionMapping const& mapping, amrex::Geometry const& geometry)
    : m_even(!first.m_even), m_source_routes(first.m_source_routes) {
  AMREX_ALWAYS_ASSERT(m_source_routes.size() == first.m_source_count);
  BindSlots(boxes, mapping, geometry);
}

ReflectedTargetRoutes::ReflectedTargetRoutes(
    ReflectedTargetRoutes& audited, amrex::BoxArray const& boxes,
    amrex::DistributionMapping const& mapping, amrex::Geometry const& geometry,
    Staging& workspace)
    : m_even(!audited.m_even), m_workspace(&workspace),
      m_source_routes(std::move(audited.m_source_routes)) {
  AMREX_ALWAYS_ASSERT(audited.m_host_released &&
                      audited.m_workspace == &workspace &&
                      m_source_routes.size() == audited.m_source_count);
  BindSlots(boxes, mapping, geometry);
}

void ReflectedTargetRoutes::BindSlots(amrex::BoxArray const& boxes,
                                      amrex::DistributionMapping const& mapping,
                                      amrex::Geometry const& geometry) {
  int const ranks = amrex::ParallelDescriptor::NProcs();
  int const my_rank = amrex::ParallelDescriptor::MyProc();
  grid::CellLookup lookup(boxes);
  detail::RankedRecords<int> remote;
  for (auto& route : m_source_routes) {
    int const q = route.outgoing_direction;
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
        ReflectedSlot(route.target_cell, q, geometry, m_even, route.slot_cell,
                      route.slot_component),
        "Reflected target even AA slot leaves the physical domain.");
    int const owner = lookup.Owner(route.slot_cell, mapping);
    if (owner == my_rank)
      m_target_sources.push_back(route.source_route_index);
    else
      remote.emplace_back(owner, route.source_route_index);
  }
  m_source_count = m_source_routes.size();
  // Local routes never enter the MPI payload.
  auto const send_offsets = detail::GroupByRank(
      std::move(remote), m_send_indices, sizeof(ReflectedTargetRoute));
  std::vector<ReflectedTargetRoute> send_routes;
  send_routes.reserve(m_send_indices.size());
  for (int index : m_send_indices) {
    send_routes.push_back(m_source_routes[index]);
  }
  auto const receive_offsets = detail::ReceiveOffsets(
      send_offsets, sizeof(ReflectedTargetRoute),
      "Too many received reflected routes for MPI_Alltoallv.");
  auto const receive_routes =
      detail::ExchangePayload(send_routes, send_offsets, receive_offsets);
  decltype(send_routes)().swap(send_routes);
  // Keep local entries first, then received entries in MPI order. Sort
  // the gather indices directly, using the same encoding as RoutedMassView.
  AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
      m_target_sources.size() <=
          std::size_t(std::numeric_limits<int>::max()) - receive_routes.size(),
      "Too many local and received reflected routes for GPU indices.");
  m_target_sources.reserve(m_target_sources.size() + receive_routes.size());
  for (int rank = 0; rank < ranks; ++rank) {
    for (int index = receive_offsets[rank]; index < receive_offsets[rank + 1];
         ++index) {
      AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
          receive_routes[index].source_rank == rank &&
              lookup.Owner(receive_routes[index].slot_cell, mapping) == my_rank,
          "Reflected route reached the wrong AA slot owner.");
      m_target_sources.push_back(-1 - index);
    }
  }
  auto const route_at = [&](int index) -> ReflectedTargetRoute const& {
    return index >= 0 ? m_source_routes[index] : receive_routes[-1 - index];
  };
  std::sort(m_target_sources.begin(), m_target_sources.end(),
            [&](int left, int right) {
              return Before(route_at(left), route_at(right));
            });
  m_target_routes.reserve(m_target_sources.size());
  for (int index : m_target_sources) {
    m_target_routes.push_back(route_at(index));
  }
  m_receive_count = receive_offsets.back();
  lbm3d::detail::CopyToDevice(m_target_sources, m_device_target_sources);
  lbm3d::detail::CopyToDevice(m_send_indices, m_device_send_indices);
  m_exchange.Define(send_offsets, receive_offsets, Workspace());
}

void ReflectedTargetRoutes::ReleaseRouteRecords() {
  std::vector<double>().swap(m_target_masses);
  std::vector<ReflectedTargetRoute>().swap(m_source_routes);
  std::vector<ReflectedTargetRoute>().swap(m_target_routes);
}

void ReflectedTargetRoutes::ReleaseHostTargets() {
  std::vector<double>().swap(m_target_masses);
  std::vector<ReflectedTargetRoute>().swap(m_target_routes);
  std::vector<int>().swap(m_send_indices);
  std::vector<int>().swap(m_target_sources);
  m_host_released = true;
}

std::vector<double> const&
ReflectedTargetRoutes::Route(double const* source_masses,
                             std::size_t source_count) {
  AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
      !m_host_released, "Reflected host routing plan has been released.");
  AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
      source_count == m_source_count,
      "Reflected route masses must match source route order.");
  for (std::size_t index = 0; index < m_send_indices.size(); ++index) {
    Workspace().send[index] = source_masses[m_send_indices[index]];
  }
  ExchangeMasses();
  RoutedMassView const view{m_target_sources.data(), source_masses,
                            Workspace().receive.data(),
                            m_target_sources.size()};
  m_target_masses.resize(view.size);
  for (int i = 0; i < static_cast<int>(view.size); ++i)
    m_target_masses[i] = view[i];
  return m_target_masses;
}

void ReflectedTargetRoutes::ExchangeMasses() {
  BL_PROFILE("LBM.ReflectedTargetRoutes::ExchangeMasses");
  // Reuse the device route's peer ranges, including tag advancement on empty
  // ranks.
  m_exchange.Begin(Workspace().receive.data());
  m_exchange.Finish(Workspace().send.data());
}

RoutedMassView ReflectedTargetRoutes::RouteDevice(
    amrex::Gpu::DeviceVector<double> const& source) {
  BL_PROFILE("LBM.ReflectedTargetRoutes::RouteDevice");
  AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
      source.size() == m_source_count,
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
      send += m_exchange.SendPeers();
      recv += m_exchange.ReceivePeers();
      peak = std::max(peak, double(m_exchange.MaxSendCount()) * sizeof(double));
      stats->route_send_peers = std::max(stats->route_send_peers, send);
    }
    (m_even ? stats->route_even_send_bytes : stats->route_odd_send_bytes) +=
        m_device_send_indices.size() * sizeof(double);
    (m_even ? stats->route_even_recv_bytes : stats->route_odd_recv_bytes) +=
        m_receive_count * sizeof(double);
    stats->routes += source.size();
    stats->route_send_bytes += m_device_send_indices.size() * sizeof(double);
    stats->route_recv_bytes += m_receive_count * sizeof(double);
    stats->route_d2h_bytes += m_device_send_indices.size() * sizeof(double);
    stats->route_h2d_bytes += m_receive_count * sizeof(double);
  }
  auto const phase = m_even ? &profile::Metrics::route_even_mpi_s
                            : &profile::Metrics::route_odd_mpi_s;
  {
    profile::HostTimer const timer(&profile::Metrics::route_mpi_s);
    profile::HostTimer const parity(phase);
    m_exchange.Begin(Workspace().receive.data());
  }
  auto const* masses = source.data();
  if (!m_device_send_indices.empty()) {
    auto const* indices = m_device_send_indices.data();
    auto* packed = Workspace().device.data();
    amrex::ParallelFor(static_cast<int>(m_device_send_indices.size()),
                       [=] AMREX_GPU_DEVICE(int index) noexcept {
                         packed[index] = masses[indices[index]];
                       });
    amrex::Gpu::copyAsync(amrex::Gpu::deviceToHost, Workspace().device.begin(),
                          Workspace().device.begin() +
                              m_device_send_indices.size(),
                          Workspace().send.begin());
    amrex::Gpu::streamSynchronize();
  }
  {
    profile::HostTimer const timer(&profile::Metrics::route_mpi_s);
    profile::HostTimer const parity(phase);
    m_exchange.Finish(Workspace().send.data());
  }
  if (m_receive_count != 0) {
    amrex::Gpu::copyAsync(amrex::Gpu::hostToDevice, Workspace().receive.begin(),
                          Workspace().receive.begin() + m_receive_count,
                          Workspace().device.begin());
  }
  return {m_device_target_sources.data(), masses, Workspace().device.data(),
          m_device_target_sources.size()};
}

} // namespace lbm3d::ibm
