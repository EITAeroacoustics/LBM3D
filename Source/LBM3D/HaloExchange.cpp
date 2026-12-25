#include <AMReX_BLProfiler.H>
#include "HaloExchange.H"
#include <MpiProfile.H>

#include <AMReX_Gpu.H>
#include <AMReX_ParallelContext.H>
#include <AMReX_ParallelDescriptor.H>

#include <mpi.h>

#include <algorithm>
#include <type_traits>

#ifdef BL_USE_TEAM
#error "LBM3D HaloExchange does not support AMReX MPI teams."
#endif

using namespace amrex;

namespace lbm3d::detail {

AMREX_GPU_DEVICE AMREX_FORCE_INLINE void
ApplyHaloExchange(MultiArray4<Population> fields, HaloExchangeTag const& tag,
                  Long global_index, Population* buffer,
                  HaloOperation operation) noexcept {
  // Segment offsets are nonnegative. Preserve the full AMReX index range
  // and reuse both quotients instead of dividing by the plane area again.
  using Offset = std::make_unsigned_t<Long>;
  Offset const cell = Offset(global_index - tag.offset);
  Offset const row = cell / Offset(tag.len[0]);
  Offset const plane = row / Offset(tag.len[1]);
  int const i = tag.lo[0] + int(cell - row * tag.len[0]);
  int const j = tag.lo[1] + int(row - plane * tag.len[1]);
  int const k = tag.lo[2] + int(plane);
  int const q = tag.q;
  if (operation == HaloOperation::ForwardPack) {
    buffer[global_index] = fields[tag.src](i + tag.shift[0], j + tag.shift[1],
                                           k + tag.shift[2], q);
  } else if (operation == HaloOperation::ForwardLocal) {
    fields[tag.dst](i, j, k, q) = fields[tag.src](
        i + tag.shift[0], j + tag.shift[1], k + tag.shift[2], q);
  } else if (operation == HaloOperation::ForwardUnpack) {
    fields[tag.dst](i, j, k, q) = buffer[global_index];
  } else if (operation == HaloOperation::ReversePack) {
    buffer[global_index] = fields[tag.dst](i, j, k, q);
  } else if (operation == HaloOperation::ReverseLocal) {
    fields[tag.src](i + tag.shift[0], j + tag.shift[1], k + tag.shift[2], q) =
        fields[tag.dst](i, j, k, q);
  } else if (operation == HaloOperation::ReverseUnpack) {
    fields[tag.src](i + tag.shift[0], j + tag.shift[1], k + tag.shift[2], q) =
        buffer[global_index];
  }
}

void LaunchHaloSegment(MultiArray4<Population> fields, Long total_cells,
                       Long first_cell, HaloExchangeTag const* tag,
                       Population* buffer, HaloOperation operation) {
  ParallelFor(total_cells, [=] AMREX_GPU_DEVICE(Long index) noexcept {
    ApplyHaloExchange(fields, *tag, index + first_cell, buffer, operation);
  });
}

void LaunchGroupedHaloExchange(MultiArray4<Population> fields, Long group_count,
                               HaloExchangeGroup const* groups,
                               HaloExchangeTag const* tags, Population* buffer,
                               HaloOperation operation) {
  ParallelFor<halo_group_size>(
      group_count * halo_group_size, [=] AMREX_GPU_DEVICE(Long index) noexcept {
        auto const& group = groups[index / halo_group_size];
        int const in_group = static_cast<int>(index % halo_group_size);
        if (in_group < group.count) {
          ApplyHaloExchange(fields, tags[group.tag_index],
                            group.first_cell + in_group, buffer, operation);
        }
      });
}

} // namespace lbm3d::detail

namespace lbm3d {

using detail::HaloOperation;
using detail::MessageDirection;

HaloExchange::HaloExchange(DistributionFab& f, Periodicity const& periodicity,
                           detail::PopulationStaging* workspace)
    : HaloExchange(f, periodicity, workspace, DependencyScope::All) {}

HaloExchange::HaloExchange(DistributionFab& f, Periodicity const& periodicity,
                           detail::PopulationStaging* workspace,
                           DependencyScope scope)
    : m_fields(f.arrays()) {
  BuildPlan(m_plan, f, periodicity);
  bool const remote = HasRemoteExchange();
  m_shared_dependencies = !remote;
  if (remote || scope == DependencyScope::All)
    BuildProducers(m_even_dependencies, m_plan, f, true);
  if (remote) {
    BuildProducers(m_odd_dependencies, m_plan, f, false);
    // Both parities use the same ordered valid FABs. Identical producers
    // therefore imply identical complements, including for empty lists.
    m_shared_dependencies =
        std::equal(m_even_dependencies.begin(), m_even_dependencies.end(),
                   m_odd_dependencies.begin(), m_odd_dependencies.end(),
                   [](auto const& a, auto const& b) {
                     auto const& x = a.remote_send_producers;
                     auto const& y = b.remote_send_producers;
                     return std::equal(x.begin(), x.end(), y.begin(), y.end());
                   });
    if (m_shared_dependencies)
      AADependencyPlan().swap(m_odd_dependencies);
  }
  CompleteDependencies(m_even_dependencies, f);
  CompleteDependencies(m_odd_dependencies, f);
  // Ordered launches only need the exclusive segment boundaries.
  auto compact = [](std::vector<Segment>& segments, bool serial,
                    std::vector<Long>& offsets) {
    if (serial && !segments.empty()) {
      offsets.reserve(segments.size() + 1);
      for (auto const& segment : segments)
        offsets.push_back(segment.offset);
      offsets.push_back(segments.back().offset + segments.back().box.numPts());
    }
    std::vector<Segment>().swap(segments);
  };
  std::vector<Segment>().swap(m_plan.send);
  compact(m_plan.recv, m_plan.serial_recv, m_plan.recv_offsets);
  compact(m_plan.local, m_plan.serial_local, m_plan.local_offsets);
  m_staging.Define(m_plan.send_count, m_plan.recv_count, workspace);
  auto const requests =
      std::max(m_plan.send_peers.Size(), m_plan.recv_peers.Size());
  m_sends.reserve(requests);
  m_receives.reserve(requests);
}

void HaloExchange::CopySegments(
    std::vector<amrex::Long> const& offsets,
    Gpu::DeviceVector<lbm3d::detail::HaloExchangeTag> const& device_tags,
    Gpu::DeviceVector<lbm3d::detail::HaloExchangeGroup> const& device_groups,
    Population* buffer, HaloOperation operation, bool serial) {
  if (device_tags.empty()) {
    return;
  }

  if (serial) {
    // Overlapping tags must execute in order. Launch them on the same
    // stream and wait once at the end of Finish, after both copy paths.
    AMREX_ALWAYS_ASSERT(offsets.size() == device_tags.size() + 1);
    for (std::size_t t = 0; t < device_tags.size(); ++t) {
      lbm3d::detail::LaunchHaloSegment(m_fields, offsets[t + 1] - offsets[t],
                                       offsets[t], device_tags.data() + t,
                                       buffer, operation);
    }
  } else {
    lbm3d::detail::LaunchGroupedHaloExchange(
        m_fields, static_cast<Long>(device_groups.size()), device_groups.data(),
        device_tags.data(), buffer, operation);
  }
}

void HaloExchange::BeginFill() { Begin(false); }

void HaloExchange::BeginScatterAA() { Begin(true); }

bool HaloExchange::HasRemoteExchange() const {
  return m_plan.send_count > 0 || m_plan.recv_count > 0;
}

void HaloExchange::Begin(bool reverse) {
  BL_PROFILE("LBM.HaloExchange::Begin");
  AMREX_ALWAYS_ASSERT_WITH_MESSAGE(!m_active,
                                   "HaloExchange::Finish must follow Begin.");
  m_active = true;
  m_reverse = reverse;
  auto const& outgoing_tags = reverse ? m_plan.recv_tags : m_plan.send_tags;
  auto const& incoming_peers = reverse ? m_plan.send_peers : m_plan.recv_peers;
  auto& workspace = m_staging.Active();
  auto& outgoing_host_buffer = reverse ? workspace.receive : workspace.send;
  auto const outgoing = reverse ? m_plan.recv_count : m_plan.send_count;

  m_tag = ParallelDescriptor::SeqNum();
  {
    profile::HostTimer const timer(&profile::Metrics::post_recv_s);
    m_receives.clear();
    auto& incoming_host_buffer = reverse ? workspace.send : workspace.receive;
    incoming_peers.Post(m_receives, incoming_host_buffer.data(), m_tag,
                        MessageDirection::Receive);
  }

  {
    profile::StreamTimer const timer(&profile::Metrics::pack_ms,
                                     !outgoing_tags.empty());
    CopySegments(
        {}, outgoing_tags, reverse ? m_plan.recv_groups : m_plan.send_groups,
        workspace.device.data(),
        reverse ? HaloOperation::ReversePack : HaloOperation::ForwardPack,
        false);
  }

  // Same-stream ordering keeps the copy after packing. Finish waits for
  // the host buffer before posting MPI sends.
  if (!outgoing_tags.empty()) {
    profile::StreamTimer const timer(&profile::Metrics::d2h_ms);
    Gpu::copyAsync(Gpu::deviceToHost, workspace.device.begin(),
                   workspace.device.begin() + outgoing,
                   outgoing_host_buffer.begin());
  }
}

void HaloExchange::Finish() {
  Finish(detail::AAStreamLayout::Plan(Gpu::numGpuStreams(), false));
}

void HaloExchange::Finish(detail::AAStreamLayout streams) {
  BL_PROFILE("LBM.HaloExchange::Finish");
  AMREX_ALWAYS_ASSERT_WITH_MESSAGE(m_active,
                                   "HaloExchange::Begin must precede Finish.");
  bool const reverse = m_reverse;
  auto const& incoming_tags = reverse ? m_plan.send_tags : m_plan.recv_tags;
  auto& incoming_host_buffer =
      reverse ? m_staging.Active().send : m_staging.Active().receive;
  auto const incoming = reverse ? m_plan.send_count : m_plan.recv_count;
  auto const& outgoing_peers = reverse ? m_plan.recv_peers : m_plan.send_peers;
  auto& workspace = m_staging.Active();
  auto& outgoing_host_buffer = reverse ? workspace.receive : workspace.send;
  auto const outgoing = reverse ? m_plan.recv_count : m_plan.send_count;

  // Stream zero stages outgoing values while interior collision continues on
  // the caller's other streams.
  {
    profile::HostTimer const timer(&profile::Metrics::sync_s);
    Gpu::streamSynchronize();
  }
  {
    profile::HostTimer const timer(&profile::Metrics::post_send_s);
    m_sends.clear();
    outgoing_peers.Post(m_sends, outgoing_host_buffer.data(), m_tag,
                        MessageDirection::Send);
  }

  // Without interior streams all collision reads are complete. Queue the
  // local copy on stream zero while MPI progresses. Overlapping forward
  // targets still unpack later on the same stream.
  auto copy_local = [&] {
    profile::StreamTimer const timer(&profile::Metrics::local_ms,
                                     !m_plan.local_tags.empty());
    CopySegments(
        m_plan.local_offsets, m_plan.local_tags, m_plan.local_groups, nullptr,
        reverse ? HaloOperation::ReverseLocal : HaloOperation::ForwardLocal,
        reverse ? false : m_plan.serial_local);
  };
  if (streams.interior_count == 0) {
    Gpu::Device::resetStreamIndex();
    copy_local();
  }

  {
    profile::HostTimer const timer(&profile::Metrics::wait_recv_s);
    for (auto& receive : m_receives) {
      receive.wait();
    }
  }

  // Reverse targets are unique by CheckReverseTargets. If forward writes
  // overlap, stream zero preserves local-before-unpack ordering.
  bool const independent = reverse || m_plan.forward_targets_disjoint;
  int const receive_stream = independent ? streams.receive : 0;
  Gpu::Device::setStreamIndex(receive_stream);
  if (!incoming_tags.empty()) {
    {
      profile::StreamTimer const timer(&profile::Metrics::h2d_ms);
      Gpu::copyAsync(Gpu::hostToDevice, incoming_host_buffer.begin(),
                     incoming_host_buffer.begin() + incoming,
                     workspace.device.begin());
    }
  }
  Gpu::Device::resetStreamIndex();

  // Both operations need completed collisions. Odd scatter also needs all
  // old valid slots to have been read before either operation writes them.
  for (int stream = 0; stream < streams.interior_count; ++stream) {
    Gpu::Device::setStreamIndex(streams.Interior(stream));
    {
      profile::HostTimer const timer(&profile::Metrics::sync_s);
      Gpu::streamSynchronize();
    }
  }
  Gpu::Device::resetStreamIndex();
  if (streams.interior_count > 0) {
    copy_local();
  }

  // Unpack follows H2D on its own stream. Local copies read valid slots
  // and write ghosts (vice versa on reverse), so only write overlap matters.
  Gpu::Device::setStreamIndex(receive_stream);
  {
    profile::StreamTimer const timer(&profile::Metrics::unpack_ms,
                                     !incoming_tags.empty());
    CopySegments(m_plan.recv_offsets, incoming_tags,
                 reverse ? m_plan.send_groups : m_plan.recv_groups,
                 workspace.device.data(),
                 reverse ? HaloOperation::ReverseUnpack
                         : HaloOperation::ForwardUnpack,
                 reverse ? false : m_plan.serial_recv);
  }

  Gpu::Device::resetStreamIndex();
  {
    profile::HostTimer const timer(&profile::Metrics::wait_send_s);
    for (auto& send : m_sends) {
      send.wait();
    }
  }

  {
    profile::HostTimer const timer(&profile::Metrics::sync_s);
    Gpu::streamSynchronizeAll();
  }
  if (auto* stats = profile::current) {
    profile::CollectStreamTimers();
    ++stats->halo_calls;
    stats->reverse_calls += reverse;
    stats->send_messages += m_sends.size();
    stats->recv_messages += m_receives.size();
    stats->send_bytes += outgoing * sizeof(Population);
    stats->recv_bytes += incoming * sizeof(Population);
    stats->max_send_peers =
        std::max(stats->max_send_peers, double(outgoing_peers.Peers()));
    stats->max_recv_peers = std::max(
        stats->max_recv_peers, double(reverse ? m_plan.send_peers.Peers()
                                              : m_plan.recv_peers.Peers()));
  }
  m_active = false;
}

} // namespace lbm3d
