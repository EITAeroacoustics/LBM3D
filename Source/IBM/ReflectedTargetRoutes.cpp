#include <DeviceTable.H>
#include <GridQuery.H>
#include <AMReX_BLProfiler.H>
#include "ReflectedTargetRoutes.H"
#include "ReflectedTargetRows.H"
#include <MpiProfile.H>

#include "MpiOffsets.H"
#include <LatticeShift.H>

#include <D3Q19.H>

#include <AMReX.H>
#include <AMReX_BoxArray.H>
#include <AMReX_DistributionMapping.H>
#include <AMReX_Geometry.H>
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
void VisitOrdered(std::vector<T> const& records, bool ordered, Less less,
                  Visit visit) {
  if (ordered || std::is_sorted(records.begin(), records.end(), less)) {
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
CanonicalRoutes(detail::LocalReflectedSources const& local,
                std::vector<double>* volumes) {
  std::vector<ReflectedTargetRoute> routes;
  if (volumes) {
    AMREX_ALWAYS_ASSERT(local.ordered && volumes->empty());
    volumes->reserve(local.path_count);
  }
  int const my_rank = amrex::ParallelDescriptor::MyProc();
  bool const sorted = local.ordered;
  VisitOrdered(local.records, sorted, SourceBefore, [&](auto const& source) {
    // One mass per key. The GPU still limits each physical path separately.
    case_io::TransportTargetData const* previous = nullptr;
    VisitOrdered(source.targets, sorted, TargetBefore, [&](auto const& target) {
      bool const same = previous && !TargetBefore(*previous, target);
      if (volumes) {
        // Accumulate every physical path in stable order, including repeats.
        if (!same)
          volumes->push_back(0.0);
        volumes->back() += target.moment.volume;
      }
      if (same)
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

detail::LocalReflectedSources::LocalReflectedSources(
    std::vector<case_io::TransportSourceData> const& sources,
    amrex::BoxArray const& layout, amrex::DistributionMapping const& owners)
    : records(sources), boxes(layout), mapping(owners) {
  int const my_rank = amrex::ParallelDescriptor::MyProc();
  grid::CellLookup lookup(boxes);
  // A cell's directions share its AMReX owner. Only reuse adjacent hits so
  // standalone plans can still supply sources in any order.
  case_io::CellIndex const* checked_cell = nullptr;
  for (auto const& source : records) {
    if (!checked_cell || *checked_cell != source.source_cell) {
      AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
          lookup.Owner(source.source_cell, mapping) == my_rank,
          "Reflected source must belong to its current MPI rank.");
      checked_cell = &source.source_cell;
    }
    CountPaths(source.targets.size());
  }
}

void detail::LocalReflectedSources::CountPaths(std::size_t count) {
  AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
      count <= std::size_t(std::numeric_limits<int>::max()) - path_count,
      "Too many reflected paths for GPU indices.");
  path_count += count;
}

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
  AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
      q >= 0 && q < d3q19::ndir,
      "Reflected target has an invalid D3Q19 direction.");
  cell = target;
  component = even ? d3q19::opposite[q] : q;
  return !even || ShiftCell(target, q, -1, geometry, cell);
}

ReflectedTargetRoutes::ReflectedTargetRoutes(
    std::vector<case_io::TransportSourceData> const& local_sources,
    amrex::BoxArray const& boxes, amrex::DistributionMapping const& mapping,
    amrex::Geometry const& geometry, bool old_step_even, Staging* workspace)
    : ReflectedTargetRoutes(
          detail::LocalReflectedSources(local_sources, boxes, mapping),
          geometry, old_step_even, workspace) {}

ReflectedTargetRoutes::ReflectedTargetRoutes(
    detail::LocalReflectedSources const& local, amrex::Geometry const& geometry,
    bool old_step_even, Staging* workspace, std::vector<double>* volumes,
    std::span<ReflectedRowCandidate const> candidates)
    : m_even(old_step_even), m_workspace(workspace),
      m_source_routes(CanonicalRoutes(local, volumes)) {
  BindSlots(local.boxes, local.mapping, geometry, candidates);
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
    Staging& workspace, std::span<ReflectedRowCandidate const> candidates)
    : m_even(!audited.m_even), m_workspace(&workspace),
      m_source_routes(std::move(audited.m_source_routes)) {
  AMREX_ALWAYS_ASSERT(audited.m_host_released &&
                      audited.m_workspace == &workspace &&
                      m_source_routes.size() == audited.m_source_count);
  BindSlots(boxes, mapping, geometry, candidates);
}

void ReflectedTargetRoutes::BindSlots(
    amrex::BoxArray const& boxes, amrex::DistributionMapping const& mapping,
    amrex::Geometry const& geometry,
    std::span<ReflectedRowCandidate const> candidates) {
  int const ranks = amrex::ParallelDescriptor::NProcs();
  int const my_rank = amrex::ParallelDescriptor::MyProc();
  grid::CellLookup lookup(boxes);
  // Search by the actual AA slot: predecessor on even steps, target on odd
  // steps. A slot outside the local proposals still uses the layout lookup.
  int last = -1;
  auto owner_of = [&](case_io::CellIndex const& cell) {
    if (candidates.empty())
      return lookup.Owner(cell, mapping);
    auto const iv = amrex::IntVect(cell);
    if (last < 0 || !boxes[last].contains(iv)) {
      auto const it = std::lower_bound(
          candidates.begin(), candidates.end(), cell,
          [](auto const& row, auto const& key) { return row.target < key; });
      last = it != candidates.end() && it->target == cell ? it->grid : -1;
      if (last < 0 || last >= boxes.size() || !boxes[last].contains(iv))
        last = lookup.Find(iv);
      AMREX_ALWAYS_ASSERT_WITH_MESSAGE(last >= 0,
                                       "Cell outside the valid grid layout.");
    }
    return mapping[last];
  };
  detail::RankedRecords<int> remote;
  for (auto& route : m_source_routes) {
    int const q = route.outgoing_direction;
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
        ReflectedSlot(route.target_cell, q, geometry, m_even, route.slot_cell,
                      route.slot_component),
        "Reflected target even AA slot leaves the physical domain.");
    int const owner = owner_of(route.slot_cell);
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
  m_received_routes =
      detail::ExchangePayload(send_routes, send_offsets, receive_offsets);
  decltype(send_routes)().swap(send_routes);
  // Keep local entries first, then received entries in MPI order. Sort
  // the gather indices directly, using the same encoding as RoutedMassView.
  AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
      m_target_sources.size() <= std::size_t(std::numeric_limits<int>::max()) -
                                     m_received_routes.size(),
      "Too many local and received reflected routes for GPU indices.");
  m_target_sources.reserve(m_target_sources.size() + m_received_routes.size());
  for (int rank = 0; rank < ranks; ++rank) {
    for (int index = receive_offsets[rank]; index < receive_offsets[rank + 1];
         ++index) {
      AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
          m_received_routes[index].source_rank == rank,
          "Reflected route reached the wrong AA slot owner.");
      m_target_sources.push_back(-1 - index);
    }
  }
  std::sort(m_target_sources.begin(), m_target_sources.end(),
            [this](int left, int right) {
              return Before(RecordAt(left), RecordAt(right));
            });
  // The first entry of each sorted slot proves its owner for the group.
  // Local entries were already checked when routing the source records.
  if (!m_received_routes.empty()) {
    for (std::size_t i = 0; i < m_target_sources.size(); ++i) {
      int const index = m_target_sources[i];
      if (index >= 0)
        continue;
      auto const& cell = RecordAt(index).slot_cell;
      if (i && RecordAt(m_target_sources[i - 1]).slot_cell == cell)
        continue;
      AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
          owner_of(cell) == my_rank,
          "Reflected route reached the wrong AA slot owner.");
    }
  }
  m_receive_count = receive_offsets.back();
  lbm3d::detail::CopyToDevice(m_target_sources, m_device_target_sources);
  m_device_send_indices.Upload(m_send_indices);
  m_exchange.Define(send_offsets, receive_offsets, Workspace());
}

void ReflectedTargetRoutes::ReleaseRouteRecords() {
  std::vector<double>().swap(m_target_masses);
  std::vector<ReflectedTargetRoute>().swap(m_source_routes);
  std::vector<ReflectedTargetRoute>().swap(m_received_routes);
}

void ReflectedTargetRoutes::ReleaseHostTargets() {
  std::vector<double>().swap(m_target_masses);
  std::vector<ReflectedTargetRoute>().swap(m_received_routes);
  std::vector<int>().swap(m_send_indices);
  std::vector<int>().swap(m_target_sources);
  m_host_released = true;
}

RoutedMassView ReflectedTargetRoutes::RouteHost(double const* source_masses,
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
  return {m_target_sources.data(), source_masses, Workspace().receive.data(),
          m_target_sources.size()};
}

std::vector<double> const&
ReflectedTargetRoutes::Route(double const* source_masses,
                             std::size_t source_count) {
  auto const view = RouteHost(source_masses, source_count);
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
  detail::ReflectedExchange::Pack(
      m_device_send_indices, Workspace(),
      [=] AMREX_GPU_DEVICE(int slot) noexcept -> double {
        return masses[slot];
      });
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
