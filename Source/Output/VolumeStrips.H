#ifndef LBM3D_VOLUME_STRIPS_H_
#define LBM3D_VOLUME_STRIPS_H_

#include <AMReX_BoxArray.H>
#include <AMReX_DistributionMapping.H>
#include <AMReX_ParallelDescriptor.H>
#include <algorithm>
#include <limits>
#include <map>
#include <utility>
#include <vector>

namespace lbm3d::volume {
inline constexpr int side = 64;
inline constexpr int capacity = side * side * side;
inline constexpr std::size_t max_tiles = 128;

struct Window {
  amrex::Box box;
  int round, writer;
};

// Use only replicated AMReX geometry and ownership for the decision. Walk
// full x rows in bounded windows, retaining only this rank's participation.
// An empty result also works for idle ranks: their local selection is empty.
// The consumer stages local work and must discard it if the final
// global fragmentation/load criteria reject the plan.
template <class Stage>
bool TryStrips(amrex::BoxArray const& boxes,
               amrex::DistributionMapping const& dm, amrex::Box const& region,
               Stage stage) {
  namespace pd = amrex::ParallelDescriptor;
  using amrex::Long;
  int const width = region.length(0);
  if (pd::NProcs() == 1 || region.numPts() < capacity || width < 2 ||
      width > capacity)
    return false;
  int const depth = std::min({side, region.length(2), capacity / width});
  int const height = std::min(region.length(1), capacity / (width * depth));
  Long const layers = 1 + (region.length(2) - 1) / depth;
  Long const strips = 1 + (region.length(1) - 1) / height;
  if (layers * strips > std::numeric_limits<int>::max())
    return false;

  struct Load {
    Long cells = 0, written = 0;
    int next = 0;
  };
  struct Contribution {
    int count = 0, edges = 0;
  };
  std::map<int, Load> load;
  std::vector<std::pair<int, amrex::Box>> parts;
  Long split = 0, peak = 0;
  int rounds = 0;
  for (Long z = region.smallEnd(2); z <= region.bigEnd(2); z += depth) {
    auto box = region;
    box.setRange(2, int(z), std::min<Long>(depth, region.bigEnd(2) - z + 1));
    for (Long y = region.smallEnd(1); y <= region.bigEnd(1); y += height) {
      box.setRange(1, int(y), std::min<Long>(height, region.bigEnd(1) - y + 1));
      boxes.intersections(box, parts);
      if (parts.size() > max_tiles)
        return false;
      std::map<int, Contribution> peers;
      for (auto const& [id, part] : parts) {
        auto& p = peers[dm[id]];
        p.count += part.numPts();
        int const area = part.length(1) * part.length(2);
        if (part.smallEnd(0) == region.smallEnd(0))
          p.edges += area;
        if (part.bigEnd(0) == region.bigEnd(0))
          p.edges -= area;
      }

      // Each rank participates at most once in a round. Minimize bytes
      // sent, breaking ties by previous write load and then rank.
      int round = 0, writer = -1, largest = 0;
      for (auto const& [rank, p] : peers) {
        auto& owner = load[rank];
        owner.cells += p.count;
        peak = std::max(peak, owner.cells);
        round = std::max(round, owner.next);
        if (p.count > largest ||
            (p.count == largest && owner.written < load.at(writer).written)) {
          largest = p.count;
          writer = rank;
        }
        // Different ownership at opposite ends proves a split row.
        split += Long(std::max(p.edges, 0)) * width;
      }
      for (auto const& peer : peers)
        load.at(peer.first).next = round + 1;
      load.at(writer).written += box.numPts();
      rounds = std::max(rounds, round + 1);
      if (peers.contains(pd::MyProc()))
        stage(Window{box, round, writer}, parts, peers);
    }
  }
  // Leave lightly fragmented regions and long dependency chains local.
  if (split < (region.numPts() + 1) / 2 ||
      rounds > 3 * (1 + (peak - 1) / capacity))
    return false;
  return true;
}
inline std::vector<Window> PlanStrips(amrex::BoxArray const& boxes,
                                      amrex::DistributionMapping const& dm,
                                      amrex::Box const& region) {
  std::vector<Window> result;
  if (!TryStrips(boxes, dm, region,
                 [&](Window w, auto&, auto const&) { result.push_back(w); }))
    return {};
  return result;
}
} // namespace lbm3d::volume
#endif
