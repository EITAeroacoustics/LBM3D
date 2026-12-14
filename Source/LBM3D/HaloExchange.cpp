#include <AMReX_BLProfiler.H>
#include "HaloExchange.H"
#include <MpiProfile.H>

#include <AMReX_Gpu.H>
#include <AMReX_ParallelContext.H>
#include <AMReX_ParallelDescriptor.H>

#include <mpi.h>

#include <algorithm>
#include <limits>

#ifdef BL_USE_TEAM
#error "LBM3D HaloExchange does not support AMReX MPI teams."
#endif

using namespace amrex;

namespace lbm3d::detail {

AMREX_GPU_DEVICE AMREX_FORCE_INLINE void
ApplyHaloExchange(HaloExchangeTag const& tag, Long global_index,
                  Population* buffer, HaloOperation operation) noexcept {
  Long const cell = global_index - tag.offset;
  int const i = tag.lo[0] + static_cast<int>(cell % tag.len[0]);
  int const j = tag.lo[1] + static_cast<int>((cell / tag.len[0]) % tag.len[1]);
  int const k =
      tag.lo[2] + static_cast<int>(cell / (Long(tag.len[0]) * tag.len[1]));
  int const q = tag.q;
  if (operation == HaloOperation::ForwardPack) {
    buffer[global_index] =
        tag.src(i + tag.shift[0], j + tag.shift[1], k + tag.shift[2], q);
  } else if (operation == HaloOperation::ForwardLocal) {
    tag.dst(i, j, k, q) =
        tag.src(i + tag.shift[0], j + tag.shift[1], k + tag.shift[2], q);
  } else if (operation == HaloOperation::ForwardUnpack) {
    tag.dst(i, j, k, q) = buffer[global_index];
  } else if (operation == HaloOperation::ReversePack) {
    buffer[global_index] = tag.dst(i, j, k, q);
  } else if (operation == HaloOperation::ReverseLocal) {
    tag.src(i + tag.shift[0], j + tag.shift[1], k + tag.shift[2], q) =
        tag.dst(i, j, k, q);
  } else if (operation == HaloOperation::ReverseUnpack) {
    tag.src(i + tag.shift[0], j + tag.shift[1], k + tag.shift[2], q) =
        buffer[global_index];
  }
}

void LaunchHaloSegment(Long total_cells, Long first_cell,
                       HaloExchangeTag const* tag, Population* buffer,
                       HaloOperation operation) {
  ParallelFor(total_cells, [=] AMREX_GPU_DEVICE(Long index) noexcept {
    ApplyHaloExchange(*tag, index + first_cell, buffer, operation);
  });
}

void LaunchGroupedHaloExchange(Long group_count,
                               HaloExchangeGroup const* groups,
                               HaloExchangeTag const* tags, Population* buffer,
                               HaloOperation operation) {
  ParallelFor<halo_group_size>(
      group_count * halo_group_size, [=] AMREX_GPU_DEVICE(Long index) noexcept {
        auto const& group = groups[index / halo_group_size];
        int const in_group = static_cast<int>(index % halo_group_size);
        if (in_group < group.count) {
          ApplyHaloExchange(tags[group.tag_index], group.first_cell + in_group,
                            buffer, operation);
        }
      });
}

} // namespace lbm3d::detail

namespace lbm3d {

using detail::HaloOperation;
constexpr Long max_mpi_values_per_message = std::numeric_limits<int>::max();

HaloExchange::HaloExchange(DistributionFab& f, Periodicity const& periodicity) {
  BuildPlan(m_plan, f, periodicity);
  BuildDependencies(m_even_dependencies, m_plan, f, true);
  BuildDependencies(m_odd_dependencies, m_plan, f, false);
  m_send_buffer.resize(m_plan.send_count);
  m_recv_buffer.resize(m_plan.recv_count);
  m_send_host_buffer.resize(m_plan.send_count);
  m_recv_host_buffer.resize(m_plan.recv_count);
}

void HaloExchange::CopySegments(
    std::vector<Segment> const& segments,
    Gpu::DeviceVector<lbm3d::detail::HaloExchangeTag> const& device_tags,
    Gpu::DeviceVector<lbm3d::detail::HaloExchangeGroup> const& device_groups,
    Population* buffer, HaloOperation operation, bool serial) {
  if (segments.empty()) {
    return;
  }

  if (serial) {
    // Overlapping tags must execute in order. Launch them on the same
    // stream and wait once at the end of Finish, after both copy paths.
    for (std::size_t t = 0; t < segments.size(); ++t) {
      lbm3d::detail::LaunchHaloSegment(
          segments[t].box.numPts(), segments[t].offset, device_tags.data() + t,
          buffer, operation);
    }
  } else {
    lbm3d::detail::LaunchGroupedHaloExchange(
        static_cast<Long>(device_groups.size()), device_groups.data(),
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
  auto const& outgoing_segments = reverse ? m_plan.recv : m_plan.send;
  auto const& outgoing_tags = reverse ? m_plan.recv_tags : m_plan.send_tags;
  auto& outgoing_buffer = reverse ? m_recv_buffer : m_send_buffer;
  auto const& incoming_peers = reverse ? m_plan.send_peers : m_plan.recv_peers;
  auto& outgoing_host_buffer =
      reverse ? m_recv_host_buffer : m_send_host_buffer;

  m_tag = ParallelDescriptor::SeqNum();
  MPI_Comm const comm = ParallelContext::CommunicatorSub();
  {
    profile::HostTimer const timer(&profile::Metrics::post_recv_s);
    m_receives.clear();
    m_receives.reserve(incoming_peers.size());
    auto& incoming_host_buffer =
        reverse ? m_send_host_buffer : m_recv_host_buffer;
    for (auto const& peer : incoming_peers) {
      int const rank = ParallelContext::global_to_local_rank(peer.rank);
      Long first = 0;
      while (first < peer.count) {
        int const count = static_cast<int>(
            std::min(peer.count - first, max_mpi_values_per_message));
        m_receives.push_back(ParallelDescriptor::Arecv(
            incoming_host_buffer.data() + peer.offset + first, count, rank,
            m_tag, comm));
        first += count;
      }
    }
  }

  {
    profile::StreamTimer const timer(&profile::Metrics::pack_ms,
                                     !outgoing_segments.empty());
    CopySegments(outgoing_segments, outgoing_tags,
                 reverse ? m_plan.recv_groups : m_plan.send_groups,
                 outgoing_buffer.data(),
                 reverse ? HaloOperation::ReversePack
                         : HaloOperation::ForwardPack,
                 false);
  }

  // Same-stream ordering keeps the copy after packing. Finish waits for
  // the host buffer before posting MPI sends.
  if (!outgoing_segments.empty()) {
    profile::StreamTimer const timer(&profile::Metrics::d2h_ms);
    Gpu::copyAsync(Gpu::deviceToHost, outgoing_buffer.begin(),
                   outgoing_buffer.end(), outgoing_host_buffer.begin());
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
  auto const& incoming_segments = reverse ? m_plan.send : m_plan.recv;
  auto const& incoming_tags = reverse ? m_plan.send_tags : m_plan.recv_tags;
  auto& incoming_buffer = reverse ? m_send_buffer : m_recv_buffer;
  auto& incoming_host_buffer =
      reverse ? m_send_host_buffer : m_recv_host_buffer;
  auto const& outgoing_peers = reverse ? m_plan.recv_peers : m_plan.send_peers;
  auto& outgoing_host_buffer =
      reverse ? m_recv_host_buffer : m_send_host_buffer;

  // Stream zero stages outgoing values while interior collision continues on
  // the caller's other streams.
  {
    profile::HostTimer const timer(&profile::Metrics::sync_s);
    Gpu::streamSynchronize();
  }
  MPI_Comm const comm = ParallelContext::CommunicatorSub();
  {
    profile::HostTimer const timer(&profile::Metrics::post_send_s);
    m_sends.clear();
    m_sends.reserve(outgoing_peers.size());
    for (auto const& peer : outgoing_peers) {
      int const rank = ParallelContext::global_to_local_rank(peer.rank);
      Long first = 0;
      while (first < peer.count) {
        int const count = static_cast<int>(
            std::min(peer.count - first, max_mpi_values_per_message));
        m_sends.push_back(ParallelDescriptor::Asend(
            outgoing_host_buffer.data() + peer.offset + first, count, rank,
            m_tag, comm));
        first += count;
      }
    }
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
  if (!incoming_segments.empty()) {
    {
      profile::StreamTimer const timer(&profile::Metrics::h2d_ms);
      Gpu::copyAsync(Gpu::hostToDevice, incoming_host_buffer.begin(),
                     incoming_host_buffer.end(), incoming_buffer.begin());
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
  {
    profile::StreamTimer const timer(&profile::Metrics::local_ms,
                                     !m_plan.local.empty());
    CopySegments(m_plan.local, m_plan.local_tags, m_plan.local_groups, nullptr,
                 reverse ? HaloOperation::ReverseLocal
                         : HaloOperation::ForwardLocal,
                 reverse ? false : m_plan.serial_local);
  }

  // Unpack follows H2D on its own stream. Local copies read valid slots
  // and write ghosts (vice versa on reverse), so only write overlap matters.
  Gpu::Device::setStreamIndex(receive_stream);
  {
    profile::StreamTimer const timer(&profile::Metrics::unpack_ms,
                                     !incoming_segments.empty());
    CopySegments(incoming_segments, incoming_tags,
                 reverse ? m_plan.send_groups : m_plan.recv_groups,
                 incoming_buffer.data(),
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
    stats->send_bytes += outgoing_host_buffer.size() * sizeof(Population);
    stats->recv_bytes += incoming_host_buffer.size() * sizeof(Population);
    stats->max_send_peers =
        std::max(stats->max_send_peers, double(outgoing_peers.size()));
    stats->max_recv_peers = std::max(
        stats->max_recv_peers,
        double(reverse ? m_plan.send_peers.size() : m_plan.recv_peers.size()));
  }
  m_active = false;
}

} // namespace lbm3d
