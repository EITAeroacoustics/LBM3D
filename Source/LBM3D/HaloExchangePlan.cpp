#include "HaloExchange.H"

#include <AMReX_Gpu.H>
#include <AMReX_ParallelDescriptor.H>
#include <AMReX_Print.H>

#include <D3Q19.H>

#include <algorithm>
#include <array>
#include <limits>
#include <unordered_map>

using namespace amrex;

namespace lbm3d {

void HaloExchange::BuildPlan(Plan& plan, DistributionFab& f,
                             Periodicity const& periodicity) {
  auto const& fb = f.getFB(IntVect(1), periodicity);
  auto const& boxes = f.boxArray();
  Long local_count = 0;
  Long send_count = 0;
  Long recv_count = 0;
  plan.serial_local = !fb.m_threadsafe_loc;
  plan.serial_recv = !fb.m_threadsafe_rcv;
  Long generic_local_count = 0;
  Long generic_send_count = 0;
  Long generic_recv_count = 0;
  for (auto const& tag : *fb.m_LocTags) {
    generic_local_count += tag.dbox.numPts() * f.nComp();
    AddTag(plan.local, tag, boxes[tag.dstIndex], local_count);
  }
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

  plan.forward_targets_disjoint = ForwardTargetsDisjoint(plan);
  CheckReverseTargets(plan, f);

  PrepareTags(f, plan.local, plan.local_tags, plan.local_groups,
              TagUsage::Local);
  PrepareTags(f, plan.send, plan.send_tags, plan.send_groups, TagUsage::Send);
  PrepareTags(f, plan.recv, plan.recv_tags, plan.recv_groups,
              TagUsage::Receive);
  plan.send_count = send_count;
  plan.recv_count = recv_count;
  Print() << "LBM_HALO_EXCHANGE active=1 pattern=aa"
          << " rank0_local_values=" << local_count << '/' << generic_local_count
          << " rank0_send_values=" << send_count << '/' << generic_send_count
          << " rank0_recv_values=" << recv_count << '/' << generic_recv_count
          << '\n';
}

bool HaloExchange::ForwardTargetsDisjoint(Plan const& plan) {
  // AMReX's thread-safety flags apply within each list. Check the two
  // lists against each other using only the ghost slots actually written.
  if (plan.local.empty() || plan.recv.empty()) {
    return true;
  }
  std::unordered_map<int, std::array<std::vector<Box>, d3q19::ndir>> incoming;
  for (auto const& segment : plan.recv) {
    incoming[segment.tag.dstIndex][segment.q].push_back(segment.box);
  }
  for (auto const& segment : plan.local) {
    auto const it = incoming.find(segment.tag.dstIndex);
    if (it != incoming.end()) {
      for (auto const& target : it->second[segment.q]) {
        if (target.intersects(segment.box)) {
          return false;
        }
      }
    }
  }
  return true;
}

void HaloExchange::CheckReverseTargets(Plan const& plan,
                                       DistributionFab const& f) {
  // Forward FillBoundary flags describe overlapping ghost destinations.
  // AA reverse writes source valid cells instead. For each q, a source cell
  // must feed at most one neighboring valid cell, including periodic images.
  auto const& boxes = f.boxArray();
  auto const& distribution = f.DistributionMap();
  std::unordered_map<int, std::array<std::vector<Box>, d3q19::ndir>> targets;
  targets.reserve(f.IndexArray().size());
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
      auto& same_population = targets[source][segment.q];
      for (Box const& previous : same_population) {
        AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
            !(target & previous).ok(),
            "AA reverse halo targets overlap for one population.");
      }
      same_population.push_back(target);
    }
  };
  check(plan.local);
  check(plan.send);
}

void HaloExchange::AddTag(std::vector<Segment>& segments,
                          FabArrayBase::CopyComTag const& tag,
                          Box const& dst_valid, Long& count) {
  // For stored component q, both exchanges touch x+c[q] for a valid cell x.
  // The next odd gather reads q there as physical opposite(q); odd scatter
  // writes q there before reverse exchange. Exclude tangential ghost strips.
  for (int q = 0; q < lbm3d::d3q19::ndir; ++q) {
    Box needed = dst_valid;
    needed.shift(0, lbm3d::d3q19::cx[q]);
    needed.shift(1, lbm3d::d3q19::cy[q]);
    needed.shift(2, lbm3d::d3q19::cz[q]);
    Box const bx = tag.dbox & needed;
    if (!bx.ok()) {
      continue;
    }
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
        !bx.intersects(dst_valid),
        "AA forward targets and reverse sources must be ghost cells.");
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
  auto const& local_indices = f.IndexArray();
  dependencies.resize(local_indices.size());
  std::vector<BoxList> remote_producers(local_indices.size());

  auto const& outgoing = even ? plan.send : plan.recv;
  for (auto const& segment : outgoing) {
    int const box_index = even ? segment.tag.srcIndex : segment.tag.dstIndex;
    int const local_box = f.localindex(box_index);
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
        local_box >= 0, "AA halo producer must belong to the local rank.");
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
    remote_producers[local_box].push_back(cells);
  }

  for (std::size_t local_box = 0; local_box < local_indices.size();
       ++local_box) {
    auto& regions = dependencies[local_box];
    regions.remote_send_producers = removeOverlap(remote_producers[local_box]);
    regions.remote_send_producers.simplify();
    regions.after_remote_cells.complementIn(boxes[local_indices[local_box]],
                                            regions.remote_send_producers);
    regions.after_remote_cells.simplify();
  }
}

void HaloExchange::PrepareTags(
    DistributionFab& f, std::vector<Segment> const& segments,
    Gpu::DeviceVector<lbm3d::detail::HaloExchangeTag>& device_tags,
    Gpu::DeviceVector<lbm3d::detail::HaloExchangeGroup>& device_groups,
    TagUsage usage) {
  if (segments.empty()) {
    return;
  }
  AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
      segments.size() <= std::numeric_limits<int>::max(),
      "AA halo has too many segments for its device tag index.");

  Gpu::HostVector<lbm3d::detail::HaloExchangeTag> host_tags(segments.size());
  std::vector<lbm3d::detail::HaloExchangeGroup> host_groups;
  constexpr Long group_size = detail::halo_group_size;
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
    Long const cells = segment.box.numPts();
    for (Long first = 0; first < cells; first += group_size) {
      host_groups.push_back(
          {segment.offset + first, static_cast<int>(t),
           static_cast<int>(std::min(group_size, cells - first))});
    }
  }
  device_tags.resize(segments.size());
  Gpu::copy(Gpu::hostToDevice, host_tags.begin(), host_tags.end(),
            device_tags.begin());
  device_groups.resize(host_groups.size());
  Gpu::copy(Gpu::hostToDevice, host_groups.begin(), host_groups.end(),
            device_groups.begin());
}

} // namespace lbm3d
