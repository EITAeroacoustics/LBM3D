#include "HaloExchange.H"

#include <AMReX_Gpu.H>
#include <AMReX_ParallelContext.H>
#include <AMReX_ParallelDescriptor.H>
#include <AMReX_Print.H>

#include <D3Q19.H>

using namespace amrex;

namespace lbm3d::detail {

void LaunchHaloExchange(Long total_cells, Long first_cell, int ntags,
                        HaloExchangeTag const* tags, Population* buffer,
                        HaloOperation operation) {
  ParallelFor(total_cells, [=] AMREX_GPU_DEVICE(Long index) noexcept {
    Long const global_index = index + first_cell;
    int left = 0;
    int right = ntags;
    while (left + 1 < right) {
      int const middle = (left + right) / 2;
      if (tags[middle].offset <= global_index) {
        left = middle;
      } else {
        right = middle;
      }
    }
    auto const& tag = tags[left];
    Long const cell = global_index - tag.offset;
    int const i = tag.lo[0] + static_cast<int>(cell % tag.len[0]);
    int const j =
        tag.lo[1] + static_cast<int>((cell / tag.len[0]) % tag.len[1]);
    int const k =
        tag.lo[2] + static_cast<int>(cell / (tag.len[0] * tag.len[1]));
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
  });
}

} // namespace lbm3d::detail

namespace lbm3d {

using detail::HaloOperation;

HaloExchange::HaloExchange(DistributionFab& f, Periodicity const& periodicity) {
  BuildPlan(m_plan, f, periodicity);
  BuildDependencies(m_even_dependencies, m_plan, f, true);
  BuildDependencies(m_odd_dependencies, m_plan, f, false);
  m_send_buffer.resize(m_plan.send_count);
  m_recv_buffer.resize(m_plan.recv_count);
  m_send_host_buffer.resize(m_plan.send_count);
  m_recv_host_buffer.resize(m_plan.recv_count);
}

void HaloExchange::BuildPlan(Plan& plan, DistributionFab& f,
                             Periodicity const& periodicity) {
  auto const& fb = f.getFB(IntVect(1), periodicity);
  auto const& boxes = f.boxArray();
  auto const& distribution = f.DistributionMap();
  Long local_count = 0;
#ifdef BL_USE_TEAM
  Long reverse_local_count = 0;
#endif
  Long send_count = 0;
  Long recv_count = 0;
  plan.serial_local = !fb.m_threadsafe_loc;
  plan.serial_recv = !fb.m_threadsafe_rcv;
  Long generic_local_count = 0;
  Long generic_send_count = 0;
  Long generic_recv_count = 0;
  for (auto const& tag : *fb.m_LocTags) {
    // AMReX team members share local tags, but each rank writes its own FABs.
    if (distribution[tag.dstIndex] != ParallelDescriptor::MyProc()) {
      continue;
    }
    generic_local_count += tag.dbox.numPts() * f.nComp();
    AddTag(plan.local, tag, boxes[tag.dstIndex], local_count);
  }
#ifdef BL_USE_TEAM
  // Forward copies write each rank's ghost FABs. The AA reverse copy writes
  // the original source valid FABs, which may belong to another team rank.
  plan.reverse_local_separate = ParallelDescriptor::TeamSize() > 1;
  if (plan.reverse_local_separate) {
    for (auto const& tag : *fb.m_LocTags) {
      if (distribution[tag.srcIndex] == ParallelDescriptor::MyProc()) {
        AddTag(plan.reverse_local, tag, boxes[tag.dstIndex],
               reverse_local_count);
      }
    }
  }
#endif
  for (auto const& [rank, tags] : *fb.m_SndTags) {
    Peer peer{rank, send_count, 0};
    for (auto const& tag : tags) {
      generic_send_count += tag.dbox.numPts() * f.nComp();
      AddTag(plan.send, tag, boxes[tag.dstIndex], send_count);
    }
    peer.count = send_count - peer.offset;
    if (peer.count > 0) {
      plan.send_peers.push_back(peer);
    }
  }
  for (auto const& [rank, tags] : *fb.m_RcvTags) {
    Peer peer{rank, recv_count, 0};
    for (auto const& tag : tags) {
      generic_recv_count += tag.dbox.numPts() * f.nComp();
      AddTag(plan.recv, tag, boxes[tag.dstIndex], recv_count);
    }
    peer.count = recv_count - peer.offset;
    if (peer.count > 0) {
      plan.recv_peers.push_back(peer);
    }
  }

  CheckReverseTargets(plan, f);

  PrepareTags(f, plan.local, plan.local_tags, TagUsage::Local);
  PrepareTags(f, plan.reverse_local, plan.reverse_local_tags, TagUsage::Local);
  PrepareTags(f, plan.send, plan.send_tags, TagUsage::Send);
  PrepareTags(f, plan.recv, plan.recv_tags, TagUsage::Receive);
  plan.send_count = send_count;
  plan.recv_count = recv_count;
  Print() << "LBM_HALO_EXCHANGE active=1 pattern=aa"
          << " rank0_local_values=" << local_count << '/' << generic_local_count
          << " rank0_send_values=" << send_count << '/' << generic_send_count
          << " rank0_recv_values=" << recv_count << '/' << generic_recv_count
          << '\n';
}

void HaloExchange::CheckReverseTargets(Plan const& plan,
                                       DistributionFab const& f) {
  // Forward FillBoundary flags describe overlapping ghost destinations.
  // AA reverse writes source valid cells instead. For each q, a source cell
  // must feed at most one neighboring valid cell, including periodic images.
  auto const& boxes = f.boxArray();
  auto const& distribution = f.DistributionMap();
  std::vector<std::vector<Box>> targets(boxes.size() * d3q19::ndir);
  auto check = [&](std::vector<Segment> const& segments) {
    for (auto const& segment : segments) {
      int const source = segment.tag.srcIndex;
      AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
          distribution[source] == ParallelDescriptor::MyProc(),
          "AA reverse halo target must belong to the writing rank.");
      Box target = segment.box;
      for (int d = 0; d < 3; ++d) {
        target.shift(d, segment.tag.sbox.smallEnd(d) -
                            segment.tag.dbox.smallEnd(d));
      }
      AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
          boxes[source].contains(target),
          "AA reverse halo target must be in a valid FAB.");
      auto& same_population = targets[source * d3q19::ndir + segment.q];
      for (Box const& previous : same_population) {
        AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
            !(target & previous).ok(),
            "AA reverse halo targets overlap for one population.");
      }
      same_population.push_back(target);
    }
  };
  check(plan.reverse_local_separate ? plan.reverse_local : plan.local);
  check(plan.send);
}

void HaloExchange::AddTag(std::vector<Segment>& segments,
                          FabArrayBase::CopyComTag const& tag,
                          Box const& dst_valid, Long& count) {
  // AA reads and writes x+c[q] after its even step. Intersecting that
  // region excludes tangential strips never accessed.
  for (int q = 0; q < lbm3d::d3q19::ndir; ++q) {
    Box needed = dst_valid;
    needed.shift(0, lbm3d::d3q19::cx[q]);
    needed.shift(1, lbm3d::d3q19::cy[q]);
    needed.shift(2, lbm3d::d3q19::cz[q]);
    Box const bx = tag.dbox & needed;
    if (!bx.ok()) {
      continue;
    }
    Segment segment;
    segment.tag = tag;
    segment.box = bx;
    segment.offset = count;
    segment.q = q;
    count += bx.numPts();
    segments.push_back(segment);
  }
}

void HaloExchange::BuildDependencies(AADependencyPlan& dependencies,
                                     Plan const& plan, DistributionFab const& f,
                                     bool even) {
  auto const& boxes = f.boxArray();
  auto const& distribution = f.DistributionMap();
  dependencies.resize(boxes.size());
  std::vector<BoxList> remote_producers(boxes.size());

  auto add_producers = [&](std::vector<Segment> const& segments,
                           std::vector<BoxList>& producers) {
    for (auto const& segment : segments) {
      int const box_index = even ? segment.tag.srcIndex : segment.tag.dstIndex;
      // A team-shared FAB is produced by its owner, not by this rank.
      if (distribution[box_index] != ParallelDescriptor::MyProc()) {
        continue;
      }
      Box cells = segment.box;
      if (even) {
        for (int d = 0; d < 3; ++d) {
          cells.shift(d, segment.tag.sbox.smallEnd(d) -
                             segment.tag.dbox.smallEnd(d));
        }
      } else {
        cells.shift(0, -lbm3d::d3q19::cx[segment.q]);
        cells.shift(1, -lbm3d::d3q19::cy[segment.q]);
        cells.shift(2, -lbm3d::d3q19::cz[segment.q]);
      }
      AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
          boxes[box_index].contains(cells),
          "AA halo producer must lie in its valid FAB.");
      producers[box_index].push_back(cells);
    }
  };

  add_producers(even ? plan.send : plan.recv, remote_producers);

  for (int index = 0; index < boxes.size(); ++index) {
    if (distribution[index] != ParallelDescriptor::MyProc()) {
      continue;
    }
    auto& regions = dependencies[index];
    regions.remote_send_producers = removeOverlap(remote_producers[index]);
    regions.remote_send_producers.simplify();
    regions.after_remote_cells.complementIn(boxes[index],
                                            regions.remote_send_producers);
    regions.after_remote_cells.simplify();
  }
}

void HaloExchange::PrepareTags(
    DistributionFab& f, std::vector<Segment> const& segments,
    Gpu::DeviceVector<lbm3d::detail::HaloExchangeTag>& device_tags,
    TagUsage usage) {
  if (segments.empty()) {
    return;
  }

  Gpu::HostVector<lbm3d::detail::HaloExchangeTag> host_tags(segments.size());
  for (std::size_t t = 0; t < segments.size(); ++t) {
    auto const& segment = segments[t];
    auto& tag = host_tags[t];
    // Remote FABs are not available on this rank. Local tags need both ends.
    if (usage != TagUsage::Receive) {
      tag.src = f.array(segment.tag.srcIndex);
    }
    if (usage != TagUsage::Send) {
      tag.dst = f.array(segment.tag.dstIndex);
    }
    tag.offset = segment.offset;
    for (int d = 0; d < 3; ++d) {
      tag.lo[d] = segment.box.smallEnd(d);
      tag.len[d] = segment.box.length(d);
      tag.shift[d] =
          segment.tag.sbox.smallEnd(d) - segment.tag.dbox.smallEnd(d);
    }
    tag.q = segment.q;
  }
  device_tags.resize(segments.size());
  Gpu::copy(Gpu::hostToDevice, host_tags.begin(), host_tags.end(),
            device_tags.begin());
}

void HaloExchange::CopySegments(
    std::vector<Segment> const& segments,
    Gpu::DeviceVector<lbm3d::detail::HaloExchangeTag> const& device_tags,
    Population* buffer, HaloOperation operation, bool serial) {
  if (segments.empty()) {
    return;
  }

  if (serial) {
    for (std::size_t t = 0; t < segments.size(); ++t) {
      lbm3d::detail::LaunchHaloExchange(
          segments[t].box.numPts(), segments[t].offset, 1,
          device_tags.data() + t, buffer, operation);
      Gpu::streamSynchronize();
    }
  } else {
    Long const total_cells =
        segments.back().offset + segments.back().box.numPts();
    lbm3d::detail::LaunchHaloExchange(total_cells, 0,
                                      static_cast<int>(segments.size()),
                                      device_tags.data(), buffer, operation);
  }
}

void HaloExchange::Fill() { Exchange(false); }

void HaloExchange::ScatterAA() { Exchange(true); }

void HaloExchange::BeginFill() { Begin(false); }

void HaloExchange::BeginScatterAA() { Begin(true); }

bool HaloExchange::HasRemoteExchange() const {
  return m_plan.send_count > 0 || m_plan.recv_count > 0;
}

void HaloExchange::Exchange(bool reverse) {
  Begin(reverse);
  Finish();
}

void HaloExchange::Begin(bool reverse) {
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

#ifdef BL_USE_TEAM
  if (ParallelDescriptor::TeamSize() > 1) {
    Gpu::streamSynchronize();
    ParallelDescriptor::MyTeam().MemoryBarrier();
  }
#endif
  m_tag = ParallelDescriptor::SeqNum();
  MPI_Comm const comm = ParallelContext::CommunicatorSub();
  m_receives.clear();
  m_receives.reserve(incoming_peers.size());
  auto& incoming_host_buffer =
      reverse ? m_send_host_buffer : m_recv_host_buffer;
  for (auto const& peer : incoming_peers) {
    int const rank = ParallelContext::global_to_local_rank(peer.rank);
    m_receives.push_back(
        ParallelDescriptor::Arecv(incoming_host_buffer.data() + peer.offset,
                                  peer.count, rank, m_tag, comm));
  }

  CopySegments(
      outgoing_segments, outgoing_tags, outgoing_buffer.data(),
      reverse ? HaloOperation::ReversePack : HaloOperation::ForwardPack, false);
  // Pack and stage on stream zero. The caller can queue interior collision
  // on other streams before Finish waits for this transfer and posts sends.
  if (!outgoing_segments.empty()) {
    Gpu::streamSynchronize();
    Gpu::copyAsync(Gpu::deviceToHost, outgoing_buffer.begin(),
                   outgoing_buffer.end(), outgoing_host_buffer.begin());
  }
}

void HaloExchange::Finish(int interior_stream_count) {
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
  Gpu::streamSynchronize();
  MPI_Comm const comm = ParallelContext::CommunicatorSub();
  m_sends.clear();
  m_sends.reserve(outgoing_peers.size());
  for (auto const& peer : outgoing_peers) {
    int const rank = ParallelContext::global_to_local_rank(peer.rank);
    m_sends.push_back(
        ParallelDescriptor::Asend(outgoing_host_buffer.data() + peer.offset,
                                  peer.count, rank, m_tag, comm));
  }
  for (auto& receive : m_receives) {
    receive.wait();
  }
  int const receive_stream = Gpu::numGpuStreams() > interior_stream_count + 1
                                 ? interior_stream_count + 1
                                 : 0;
  Gpu::Device::setStreamIndex(receive_stream);
  if (!incoming_segments.empty()) {
    Gpu::copyAsync(Gpu::hostToDevice, incoming_host_buffer.begin(),
                   incoming_host_buffer.end(), incoming_buffer.begin());
  }
  Gpu::Device::resetStreamIndex();

  // AA local copies can read cells that the interior collision writes.
  // Wait for the streams used by interior collision before local copies.
  for (int stream = 1; stream <= interior_stream_count; ++stream) {
    Gpu::Device::setStreamIndex(stream);
    Gpu::streamSynchronize();
  }
  Gpu::Device::resetStreamIndex();
  if (reverse && m_plan.reverse_local_separate) {
    CopySegments(m_plan.reverse_local, m_plan.reverse_local_tags, nullptr,
                 HaloOperation::ReverseLocal, false);
  } else {
    CopySegments(m_plan.local, m_plan.local_tags, nullptr,
                 reverse ? HaloOperation::ReverseLocal
                         : HaloOperation::ForwardLocal,
                 reverse ? false : m_plan.serial_local);
  }
  Gpu::streamSynchronizeAll();
  // Local and remote AA destinations may overlap; unpack after local copies.
  Gpu::Device::setStreamIndex(receive_stream);
  CopySegments(incoming_segments, incoming_tags, incoming_buffer.data(),
               reverse ? HaloOperation::ReverseUnpack
                       : HaloOperation::ForwardUnpack,
               reverse ? false : m_plan.serial_recv);
  Gpu::Device::resetStreamIndex();
  for (auto& send : m_sends) {
    send.wait();
  }
  Gpu::streamSynchronizeAll();
#ifdef BL_USE_TEAM
  if (ParallelDescriptor::TeamSize() > 1) {
    ParallelDescriptor::MyTeam().MemoryBarrier();
  }
#endif
  m_active = false;
}

} // namespace lbm3d
