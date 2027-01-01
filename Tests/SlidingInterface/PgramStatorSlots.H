#ifndef LBM3D_PGRAM_STATOR_SLOTS_H_
#define LBM3D_PGRAM_STATOR_SLOTS_H_

#include "PgramFlow.H"
#include <GridQuery.H>
#include <PopulationMessages.H>
#include <AMReX_Geometry.H>
#include <map>
#include <type_traits>
#include <unordered_map>

namespace lbm3d::sliding::pgram {

// Each rank traverses the same static row order. Only a target owner
// supplies values. On an even step the valid upstream slot can belong to
// another FAB or rank, including a cell inactive in the physical stator.
class StatorSlots {
public:
  struct Read {
    int site, fab;
  };

  // CUDA extended lambdas must be able to name these record types.
  struct Target {
    int site, index, fab;
    unsigned elsewhere;
  };
  struct Send {
    int site, q;
  };
  struct Slot {
    int index, fab, component;
  };
  struct Move {
    Send source;
    Slot dest;
  };

private:
  Grid grid;
  amrex::IntVect origin;
  amrex::BoxArray boxes;
  amrex::DistributionMapping mapping;
  Device<Read> samples;
  Device<Target> targets;
  Device<Move> cross;
  Device<Send> exports;
  Device<Slot> imports;
  lbm3d::detail::PopulationMessages sends, receives;
  lbm3d::detail::ExchangeStaging<Population> stage;
  std::vector<amrex::ParallelDescriptor::Message> requests;

public:
  AMREX_GPU_HOST_DEVICE static amrex::IntVect
  location(Grid g, amrex::IntVect lo, int index) {
    return lo + amrex::IntVect(index % g.nx, index / g.nx % g.ny,
                               index / (g.nx * g.ny));
  }

  StatorSlots(Layout const& plan, DistributionFab const& state,
              amrex::Geometry const& geometry)
      : grid(plan.grid), origin(geometry.Domain().smallEnd()),
        boxes(state.boxArray()), mapping(state.DistributionMap()) {
    // Split native domains have no cross-rank stator writes. Reject
    // using a retained side with a distributed stator row set.
    if (plan.owner >= 0) {
      AMREX_ALWAYS_ASSERT(amrex::ParallelDescriptor::NProcs() == 2 &&
                          plan.owner == amrex::ParallelDescriptor::MyProc());
      for (int owner : mapping.ProcessorMap())
        AMREX_ALWAYS_ASSERT(owner == 0);
    }
    auto const& domain = geometry.Domain();
    auto const error = lbm3d::grid::CellLayoutError(boxes, mapping, &domain);
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(error.empty(), error);
    amrex::IntVect const extent(grid.nx, grid.ny, grid.nz);
    AMREX_ALWAYS_ASSERT(geometry.isAllPeriodic() && domain.length() == extent &&
                        boxes.numPts() == domain.numPts());
    int const rank = amrex::ParallelDescriptor::MyProc();
    lbm3d::grid::CellLookup lookup(boxes);
    // Query a native address once. Discard this cache before stepping.
    struct Binding {
      int block = -1, sampled = -1;
      bool target = false;
    };
    std::unordered_map<int, Binding> cache;
    auto bind = [&](int index) -> Binding& {
      auto& cell = cache[index];
      if (cell.block < 0) {
        cell.block = lookup.Find(location(grid, origin, index));
        AMREX_ALWAYS_ASSERT(cell.block >= 0);
      }
      return cell;
    };
    auto local = [&](int global) {
      int const fab = state.localindex(global);
      AMREX_ALWAYS_ASSERT(fab >= 0);
      return fab;
    };
    Host<Read> reads;
    auto sample = [&](int site) {
      auto const& n = plan.nodes[site];
      if (n.side)
        return;
      auto& b = bind(n.index);
      if (b.sampled < 0) {
        b.sampled = site;
        if (mapping[b.block] == rank)
          reads.push_back({site, local(b.block)});
      }
      AMREX_ALWAYS_ASSERT(b.sampled == site);
    };
    Host<Target> rows;
    Host<Move> other;
    std::map<int, Host<Slot>> incoming;
    std::map<int, Host<Send>> outgoing;
    for (auto const& row : plan.rows) {
      auto const& n = plan.nodes[row.site];
      if (n.side)
        continue;
      sample(row.site);
      auto& cell = bind(n.index);
      // Translation by -c_q and direction reversal are bijective for each
      // q. One physical row per cell therefore implies one writer per slot.
      AMREX_ALWAYS_ASSERT(!cell.target);
      cell.target = true;
      int const block = cell.block, owner = mapping[block];
      unsigned mask = 0;
      for (int q = 1; q < d3q19::ndir; ++q) {
        int const component = d3q19::opposite[q];
        int const index = grid.move(n.index, component);
        int const upstream = bind(index).block;
        if (upstream == block)
          continue;
        mask |= 1u << q;
        int const dest = mapping[upstream];
        if (dest == rank) {
          Slot const slot{index, local(upstream), component};
          if (owner == rank)
            other.push_back({{row.site, q}, slot});
          else
            incoming[owner].push_back(slot);
        } else if (owner == rank) {
          outgoing[dest].push_back({row.site, q});
        }
      }
      if (owner == rank)
        rows.push_back({row.site, n.index, local(block), mask});
    }
    for (auto const& t : plan.stencil)
      sample(t.site);
    auto pack = [](auto& peers, auto& messages, auto& device) {
      using Item = typename std::decay_t<decltype(device)>::value_type;
      Host<Item> flat;
      for (auto& [peer, values] : peers) {
        messages.Add(peer, flat.size(), values.size());
        flat.insert(flat.end(), values.begin(), values.end());
      }
      AMREX_ALWAYS_ASSERT(flat.size() <= std::numeric_limits<int>::max());
      device = upload(flat);
    };
    pack(outgoing, sends, exports);
    pack(incoming, receives, imports);
    stage.Grow(exports.size(), imports.size());
    requests.reserve(sends.Size() + receives.Size());
    samples = upload(reads);
    targets = upload(rows);
    AMREX_ALWAYS_ASSERT(other.size() <= std::numeric_limits<int>::max());
    cross = upload(other);
  }

  auto lower() const { return origin; }
  auto const& reads() const { return samples; }
  auto rowCount() const { return targets.size(); }
  auto remoteCount() const { return exports.size(); }
  auto crossingCount() const { return exports.size() + cross.size(); }

  void check(DistributionFab const& field) const {
    AMREX_ALWAYS_ASSERT(field.boxArray() == boxes &&
                        field.DistributionMap() == mapping);
  }

  // The callback returns the encoded population on the physical target
  // owner. Only even steps exchange remote slots, before forward halo fill.
  template <class Value>
  void write(DistributionFab& field, bool even, Value value) {
    check(field);
    auto const data = field.arrays();
    auto const g = grid;
    auto const lo = origin;
    auto const* local = targets.data();
    auto* buffer = stage.device.data();
    if (even) {
      int const tag = amrex::ParallelDescriptor::SeqNum();
      requests.clear();
      receives.Post(requests, stage.receive.data(), tag,
                    lbm3d::detail::MessageDirection::Receive);
      if (!exports.empty()) {
        auto const* src = exports.data();
        amrex::ParallelFor(int(exports.size()),
                           [=] AMREX_GPU_DEVICE(int i) noexcept {
                             buffer[i] = value(src[i].site, src[i].q);
                           });
        amrex::Gpu::copy(amrex::Gpu::deviceToHost, buffer,
                         buffer + exports.size(), stage.send.begin());
        sends.Post(requests, stage.send.data(), tag,
                   lbm3d::detail::MessageDirection::Send);
      }
    }
    amrex::ParallelFor(
        int(targets.size()), [=] AMREX_GPU_DEVICE(int i) noexcept {
          constexpr auto opp = d3q19::opposite;
          auto const t = local[i];
          for (int q = 0; q < d3q19::ndir; ++q) {
            if (even && (t.elsewhere & (1u << q)))
              continue;
            int const component = even ? opp[q] : q;
            int const index = even ? g.move(t.index, component) : t.index;
            data[t.fab](location(g, lo, index), component) = value(t.site, q);
          }
        });
    if (even) {
      auto const* moves = cross.data();
      amrex::ParallelFor(int(cross.size()),
                         [=] AMREX_GPU_DEVICE(int i) noexcept {
                           auto const m = moves[i];
                           auto const d = m.dest;
                           data[d.fab](location(g, lo, d.index), d.component) =
                               value(m.source.site, m.source.q);
                         });
      for (auto& request : requests)
        request.wait();
      if (!imports.empty()) {
        amrex::Gpu::copy(amrex::Gpu::hostToDevice, stage.receive.begin(),
                         stage.receive.begin() + imports.size(), buffer);
        auto const* dst = imports.data();
        amrex::ParallelFor(
            int(imports.size()), [=] AMREX_GPU_DEVICE(int i) noexcept {
              auto const d = dst[i];
              data[d.fab](location(g, lo, d.index), d.component) = buffer[i];
            });
      }
    }
    amrex::Gpu::streamSynchronize();
  }
};
} // namespace lbm3d::sliding::pgram
#endif
