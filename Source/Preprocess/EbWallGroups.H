#ifndef LBM3D_EB_WALL_GROUPS_H_
#define LBM3D_EB_WALL_GROUPS_H_
#include "DistributedRecords.H"
#include <EbTransportData.H>
#include <AMReX_BoxArray.H>
#include <AMReX_DistributionMapping.H>
#include <AMReX_ParallelDescriptor.H>
#include <map>
#include <set>
namespace lbm3d::preprocess {
// Identify a component by its lexicographically smallest fine EB2 cell.
// Only shared facets participate in label propagation. Owners are temporary.
inline auto LabelWallGroups(std::vector<case_io::EbBlock>& blocks,
                            amrex::BoxArray const& boxes,
                            amrex::DistributionMapping const& mapping, int n) {
  namespace mpi = amrex::ParallelDescriptor;
  using Cell = case_io::CellIndex;
  std::map<Cell, Cell> parent;
  auto root = [&](Cell key) {
    while (parent.at(key) != key) {
      parent.at(key) = parent.at(parent.at(key));
      key = parent.at(key);
    }
    return key;
  };
  std::vector<std::set<Cell>> used(blocks.size());
  for (std::size_t i = 0; i < blocks.size(); ++i) {
    for (auto const& s : blocks[i].stencils)
      parent.try_emplace(s.facet, s.facet);
    for (auto const& source : blocks[i].sources)
      for (auto const& row : source.guards) {
        Cell first{};
        bool start = true;
        for (int record : row.contacts) {
          int const pair = std::abs(record);
          constexpr int radix = case_io::EbWallGuard::radix;
          for (int code : {pair % radix, pair / radix}) {
            if (!code)
              continue;
            auto const key = case_io::WallFacetCell(source.source, n, code);
            used[i].insert(key);
            parent.try_emplace(key, key);
            if (start)
              first = key;
            start = false;
            auto const a = root(first), b = root(key);
            parent.at(std::max(a, b)) = std::min(a, b);
          }
          start = record < 0;
        }
      }
  }
  using Buffer = std::vector<std::vector<char>>;
  int const ranks = mpi::NProcs();
  std::map<Cell, Cell> labels;
  std::vector<std::vector<Cell>> remote(ranks), subscribers(ranks);
  Buffer requests(ranks);
  for (auto const& entry : parent) {
    auto const& key = entry.first;
    auto const id = root(key);
    labels.emplace(id, id);
    auto const cell = amrex::coarsen(amrex::IntVect(key), n);
    auto const hits = boxes.intersections(amrex::Box(cell, cell));
    AMREX_ALWAYS_ASSERT(hits.size() == 1);
    int const owner = mapping[hits.front().first];
    if (owner != mpi::MyProc()) {
      remote[owner].push_back(id);
      AppendRecord(requests[owner], key);
    }
  }
  auto receive = [&](Buffer&& send, auto consume) {
    auto const chunks = ExchangeByteChunks(std::move(send));
    for (int peer = 0; peer < ranks; ++peer) {
      auto cursor = chunks.offsets[peer];
      auto const end = chunks.offsets[peer + 1];
      std::size_t index = 0;
      while (cursor < end)
        consume(peer, index++, ReadRecord<Cell>(chunks.bytes, cursor, end));
    }
  };
  receive(std::move(requests), [&](int peer, std::size_t, Cell const& key) {
    // The owner need not have any reflected departures of its own.
    parent.try_emplace(key, key);
    auto const id = root(key);
    labels.try_emplace(id, id);
    subscribers[peer].push_back(id);
  });
  int changed = 1;
  while (changed) {
    changed = 0;
    auto relax = [&](auto const& from, auto const& to) {
      Buffer outgoing(ranks);
      for (int peer = 0; peer < ranks; ++peer)
        for (auto const& id : from[peer])
          AppendRecord(outgoing[peer], labels.at(id));
      receive(std::move(outgoing),
              [&](int peer, std::size_t index, Cell const& value) {
                auto& label = labels.at(to[peer].at(index));
                if (value < label) {
                  label = value;
                  changed = 1;
                }
              });
    };
    relax(remote, subscribers);
    relax(subscribers, remote);
    mpi::ReduceIntMax(changed);
  }
  for (std::size_t i = 0; i < blocks.size(); ++i)
    for (auto const& key : used[i]) {
      auto const label = labels.at(root(key));
      if (label != key)
        blocks[i].wall_groups.push_back({key, label});
    }
  std::map<Cell, Cell> stencil_roots;
  for (auto const& block : blocks)
    for (auto const& s : block.stencils)
      stencil_roots.emplace(s.facet, labels.at(root(s.facet)));
  return stencil_roots;
}
} // namespace lbm3d::preprocess
#endif
