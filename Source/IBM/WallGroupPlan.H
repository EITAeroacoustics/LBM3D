#ifndef LBM3D_WALL_GROUP_PLAN_H_
#define LBM3D_WALL_GROUP_PLAN_H_

#include "WallExchange.H"
#include <algorithm>
#include <array>

namespace lbm3d::ibm {

// Construct after the solver has mapped the package. The same group may have
// several local constraints but contributes just one minimum per rank.
struct WallGroupPlan {
  using Cell = case_io::CellIndex;
  using Exchange = WallExchange::Exchange;
  using Edge = std::pair<int, int>; // peer, local group slot
  struct Round {
    Exchange send, receive;
    std::size_t DeviceBytes() const {
      return send.DeviceBytes() + receive.DeviceBytes();
    }
  };
  Round first, reply;
  std::vector<int> lengths;
  std::vector<MPI_Status> statuses;
  std::vector<double> scratch;

  // Group and center factors lie in [0,1]. The minimum identity 1 need not
  // travel. Each precomputed peer slice sends either its dense vector or
  // strictly fewer doubles as (local slice offset, value) pairs. A zero
  // length still matches the posted receive. No count exchange is needed.
  void Pack(Exchange& send) {
    int lane = 0;
    for (int peer : send.peers) {
      auto* values = send.values.data() + send.offsets[peer];
      int const size = send.counts[peer];
      int used = 0;
      for (int i = 0; i < size; ++i) {
        if (values[i] == 1.)
          continue;
        if (used + 2 >= size) {
          used = size;
          break;
        }
        scratch[used++] = double(i);
        scratch[used++] = values[i];
      }
      if (used && used < size)
        std::copy_n(scratch.begin(), used, values);
      lengths[lane++] = used;
    }
  }

  // Transfer posts receives first. A fully inactive batch needs neither
  // a copy back to the GPU nor a reduction kernel. Mixed batches must reset
  // the omitted slots, including those of entirely inactive peers.
  bool Restore(Exchange& receive) {
    int lane = 0;
    bool active = false;
    for (int peer : receive.peers) {
      int& count = lengths[lane];
      BL_MPI_REQUIRE(MPI_Get_count(&statuses[lane], MPI_DOUBLE, &count));
      AMREX_ALWAYS_ASSERT(count >= 0 && count <= receive.counts[peer]);
      active |= count != 0;
      ++lane;
    }
    if (!active)
      return false;
    lane = 0;
    for (int peer : receive.peers) {
      int const count = lengths[lane++];
      int const size = receive.counts[peer];
      if (count == size)
        continue;
      AMREX_ALWAYS_ASSERT(count % 2 == 0);
      auto* values = receive.values.data() + receive.offsets[peer];
      std::copy_n(values, count, scratch.begin());
      std::fill_n(values, size, 1.);
      for (int i = 0; i < count; i += 2) {
        double const slot = scratch[i];
        AMREX_ALWAYS_ASSERT(slot >= 0 && slot < size && int(slot) == slot);
        values[int(slot)] = scratch[i + 1];
      }
    }
    return true;
  }

  // Direct exchange costs at most twice the owner round trip for p <= 4.
  // Larger groups keep linear traffic. Their reductions share the first
  // messages with direct groups; only these groups need a return message.
  static constexpr int direct_limit = 4;

  // Group and center rounds never overlap. Reserve for the largest peer
  // slice and request batch, including ranks with only center traffic.
  void Reserve(Exchange const& tx, Exchange const& rx) {
    statuses.resize(
        std::max(statuses.size(), tx.peers.size() + rx.peers.size()));
    lengths.resize(
        std::max({lengths.size(), tx.peers.size(), rx.peers.size()}));
    auto max_count = scratch.size();
    for (auto const* plan : {&tx, &rx})
      for (int peer : plan->peers)
        max_count = std::max(max_count, std::size_t(plan->counts[peer]));
    scratch.resize(max_count);
  }

  void Build(std::vector<Cell> const& roots, int local_count,
             Exchange const& requests, Exchange const& owned) {
    namespace mpi = amrex::ParallelDescriptor;
    int const rank = mpi::MyProc();
    constexpr int relay = -2;
    using Partners = std::array<int, direct_limit - 1>;
    static_assert(sizeof(Partners) == (direct_limit - 1) * sizeof(int));
    std::vector<Partners> answers(owned.groups.size()),
        partners(requests.groups.size());
    std::map<int, std::vector<int>> consumers;
    for (int peer : owned.peers)
      for (int i = 0; i < owned.counts[peer]; ++i)
        consumers[owned.groups[owned.offsets[peer] + i]].push_back(peer);

    std::vector<Edge> send, receive, scatter, gather;
    for (int peer : owned.peers)
      for (int i = 0; i < owned.counts[peer]; ++i) {
        int const slot = owned.offsets[peer] + i;
        int const group = owned.groups[slot];
        auto const& peers = consumers.at(group);
        receive.emplace_back(peer, group);
        auto& list = answers[slot];
        list.fill(-1);
        if (peers.size() >= direct_limit) {
          list[0] = relay;
          scatter.emplace_back(peer, group);
          continue;
        }
        // An owner without sources consumes the result for diagnostics.
        // It never needs to send the neutral factor in a direct exchange.
        int next = 0;
        if (group < local_count) {
          send.emplace_back(peer, group);
          list[next++] = rank;
        }
        for (int other : peers)
          if (other != peer)
            list[next++] = other;
      }
    // Reverse the discovery requests once. A fixed-size answer bounds
    // setup traffic even if a single group spans thousands of ranks.
    MPI_Datatype record;
    BL_MPI_REQUIRE(MPI_Type_contiguous(direct_limit - 1, MPI_INT, &record));
    BL_MPI_REQUIRE(MPI_Type_commit(&record));
    BL_MPI_REQUIRE(
        MPI_Alltoallv(answers.data(), owned.counts.data(), owned.offsets.data(),
                      record, partners.data(), requests.counts.data(),
                      requests.offsets.data(), record, mpi::Communicator()));
    BL_MPI_REQUIRE(MPI_Type_free(&record));
    for (int owner : requests.peers)
      for (int i = 0; i < requests.counts[owner]; ++i) {
        int const slot = requests.offsets[owner] + i;
        int const group = requests.groups[slot];
        send.emplace_back(owner, group);
        auto const& list = partners[slot];
        if (list[0] == relay) {
          gather.emplace_back(owner, group);
          continue;
        }
        for (int peer : list) {
          if (peer < 0)
            break;
          AMREX_ALWAYS_ASSERT(peer != rank && peer < mpi::NProcs());
          receive.emplace_back(peer, group);
          if (peer != owner)
            send.emplace_back(peer, group);
        }
      }
    // Local slot numbers vary with the partition. Sort both ends by the
    // global root within each peer so the time loop sends only factors.
    auto build = [&](std::vector<Edge>& edges, Exchange& plan) {
      if (edges.empty())
        return;
      std::sort(edges.begin(), edges.end(), [&](Edge const& a, Edge const& b) {
        return a.first != b.first ? a.first < b.first
                                  : roots[a.second] < roots[b.second];
      });
      AMREX_ALWAYS_ASSERT(std::adjacent_find(edges.begin(), edges.end()) ==
                          edges.end());
      AMREX_ALWAYS_ASSERT(edges.size() <= std::numeric_limits<int>::max() / 3);
      plan.counts.resize(mpi::NProcs());
      plan.groups.reserve(edges.size());
      for (auto const& [peer, group] : edges) {
        ++plan.counts[peer];
        plan.groups.push_back(group);
      }
      plan.Prepare();
      plan.Upload();
      std::vector<int>().swap(plan.groups);
    };
    build(send, first.send);
    build(receive, first.receive);
    build(scatter, reply.send);
    build(gather, reply.receive);
    Reserve(first.send, first.receive);
    Reserve(reply.send, reply.receive);
  }
};
} // namespace lbm3d::ibm
#endif
