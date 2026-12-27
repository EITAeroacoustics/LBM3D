#include "HaloExchange.H"
#include "BoundaryPlan.H"
#include "DeviceTable.H"

#include <AMReX_Gpu.H>
#include <AMReX_ParallelDescriptor.H>
#include <AMReX_Print.H>

#include <D3Q19.H>

#include <algorithm>
#include <bit>
#include <array>
#include <limits>
#include <unordered_map>

using namespace amrex;

namespace lbm3d {

void HaloExchange::BuildPlan(Plan& plan, DistributionFab& f,
                             Periodicity const& periodicity) {
  auto const& fb = f.getFB(IntVect(1), periodicity);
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
    AddTag(plan.local, tag, f, TagUsage::Local, local_count);
  }
  for (auto const& [rank, tags] : *fb.m_SndTags) {
    Long const start = send_count;
    for (auto const& tag : tags) {
      generic_send_count += tag.dbox.numPts() * f.nComp();
      AddTag(plan.send, tag, f, TagUsage::Send, send_count);
    }
    plan.send_peers.Add(rank, start, send_count - start);
  }
  for (auto const& [rank, tags] : *fb.m_RcvTags) {
    Long const start = recv_count;
    for (auto const& tag : tags) {
      generic_recv_count += tag.dbox.numPts() * f.nComp();
      AddTag(plan.recv, tag, f, TagUsage::Receive, recv_count);
    }
    plan.recv_peers.Add(rank, start, recv_count - start);
  }

  plan.forward_targets_disjoint = ForwardTargetsDisjoint(plan);
  CheckReverseTargets(plan, f);

  PrepareTags(plan.local, plan.local_tags, plan.local_groups);
  PrepareTags(plan.send, plan.send_tags, plan.send_groups);
  PrepareTags(plan.recv, plan.recv_tags, plan.recv_groups);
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
  // The completed receive list stays immutable throughout this check.
  using Targets = std::array<std::vector<Box const*>, d3q19::ndir>;
  std::unordered_map<int, Targets> incoming;
  for (auto const& segment : plan.recv) {
    incoming[segment.dst][segment.q].push_back(&segment.box);
  }
  for (auto const& segment : plan.local) {
    auto const it = incoming.find(segment.dst);
    if (it != incoming.end()) {
      for (auto const* target : it->second[segment.q]) {
        if (target->intersects(segment.box)) {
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
    int previous_src = -1;
    Box valid;
    for (auto const& segment : segments) {
      if (segment.src != previous_src) {
        int const source = f.IndexArray()[segment.src];
        AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
            distribution[source] == ParallelDescriptor::MyProc(),
            "AA reverse halo target must belong to the writing rank.");
        valid = boxes[source];
        previous_src = segment.src;
      }
      Box target = segment.box;
      target.shift(segment.shift);
      AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
          valid.contains(target),
          "AA reverse halo target must be in a valid FAB.");
      auto& same_population = targets[segment.src][segment.q];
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
                          DistributionFab const& f, TagUsage usage,
                          Long& count) {
  int const src = usage == TagUsage::Receive ? -1 : f.localindex(tag.srcIndex);
  int const dst = usage == TagUsage::Send ? -1 : f.localindex(tag.dstIndex);
  AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
      (usage == TagUsage::Receive || src >= 0) &&
          (usage == TagUsage::Send || dst >= 0),
      "AA halo tag is missing a required local FAB.");
  IntVect const shift = tag.sbox.smallEnd() - tag.dbox.smallEnd();
  Box const& dst_valid = f.boxArray()[tag.dstIndex];
  // For stored component q, both exchanges touch x+c[q] for a valid cell x.
  // The next odd gather reads q there as physical opposite(q); odd scatter
  // writes q there before reverse exchange. Exclude tangential ghost strips.
  auto directions = detail::OneStepDirections(dst_valid, tag.dbox);
  for (; directions; directions &= directions - 1) {
    int const q = std::countr_zero(directions);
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
    segments.push_back({src, dst, shift, bx, q, count});
    count += bx.numPts();
  }
}

void HaloExchange::BuildProducers(AADependencyPlan& dependencies,
                                  Plan const& plan, DistributionFab const& f,
                                  bool even) {
  auto const& boxes = f.boxArray();
  auto const& local_indices = f.IndexArray();
  dependencies.resize(local_indices.size());

  auto const& outgoing = even ? plan.send : plan.recv;
  for (auto const& segment : outgoing) {
    int const local_box = even ? segment.src : segment.dst;
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
        local_box >= 0, "AA halo producer must belong to the local rank.");
    Box cells = segment.box;
    if (even) {
      cells.shift(segment.shift);
    } else {
      cells.shift(0, -lbm3d::d3q19::cx[segment.q]);
      cells.shift(1, -lbm3d::d3q19::cy[segment.q]);
      cells.shift(2, -lbm3d::d3q19::cz[segment.q]);
    }
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
        boxes[local_indices[local_box]].contains(cells),
        "AA halo producer must lie in its valid FAB.");
    dependencies[local_box].remote_send_producers.push_back(cells);
  }

  for (auto& regions : dependencies) {
    auto& producers = regions.remote_send_producers;
    if (producers.size() == 0)
      continue;
    producers = removeOverlap(producers);
    producers.simplify();
  }
}

void HaloExchange::CompleteDependencies(AADependencyPlan& dependencies,
                                        DistributionFab const& f) {
  auto const& boxes = f.boxArray();
  auto const& local_indices = f.IndexArray();
  for (std::size_t i = 0; i < dependencies.size(); ++i) {
    auto& regions = dependencies[i];
    auto const& producers = regions.remote_send_producers;
    Box const& valid = boxes[local_indices[i]];
    if (producers.size() == 0) {
      regions.after_remote_cells.push_back(valid);
      continue;
    }
    regions.after_remote_cells.complementIn(valid, producers);
    regions.after_remote_cells.simplify();
  }
}

void HaloExchange::PrepareTags(
    std::vector<Segment> const& segments,
    Gpu::DeviceVector<lbm3d::detail::HaloExchangeTag>& device_tags,
    Gpu::DeviceVector<lbm3d::detail::HaloExchangeGroup>& device_groups) {
  if (segments.empty()) {
    return;
  }
  AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
      segments.size() <= std::numeric_limits<int>::max(),
      "AA halo has too many segments for its device tag index.");

  Gpu::HostVector<lbm3d::detail::HaloExchangeTag> host_tags;
  host_tags.resize(segments.size(), amrex::GrowthStrategy::Exact);
  std::vector<lbm3d::detail::HaloExchangeGroup> host_groups;
  constexpr Long group_size = detail::halo_group_size;
  // AddTag packs consecutive nonempty segments. Count each tail separately.
  Long group_count = 1 + (segments.back().box.numPts() - 1) / group_size;
  for (std::size_t t = 1; t < segments.size(); ++t) {
    Long const cells = segments[t].offset - segments[t - 1].offset;
    group_count += 1 + (cells - 1) / group_size;
  }
  host_groups.reserve(group_count);
  for (std::size_t t = 0; t < segments.size(); ++t) {
    auto const& segment = segments[t];
    auto& tag = host_tags[t];
    tag.src = segment.src;
    tag.dst = segment.dst;
    tag.offset = segment.offset;
    for (int d = 0; d < 3; ++d) {
      tag.lo[d] = segment.box.smallEnd(d);
      tag.len[d] = segment.box.length(d);
      tag.shift[d] = segment.shift[d];
    }
    tag.q = segment.q;
    Long const cells = segment.box.numPts();
    for (Long first = 0; first < cells; first += group_size) {
      host_groups.push_back(
          {segment.offset + first, static_cast<int>(t),
           static_cast<int>(std::min(group_size, cells - first))});
    }
  }
  device_tags.resize(segments.size(), amrex::GrowthStrategy::Exact);
  Gpu::copy(Gpu::hostToDevice, host_tags.begin(), host_tags.end(),
            device_tags.begin());
  detail::CopyToDevice(host_groups, device_groups);
}

} // namespace lbm3d
