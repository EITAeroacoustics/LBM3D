#include "FineInterfaceExchange.H"
#include <LBM3D.H>
#include <MpiProfile.H>
#include <AMReX_GpuLaunch.H>
#include <AMReX_ParallelContext.H>

#include <algorithm>
#include <limits>
#include <map>

using namespace amrex;

namespace lbm3d::detail {
namespace {
constexpr int tile_size = 64;
using Tile = FineInterfaceExchange::Tile;
using Groups = std::map<int, std::vector<Tile>>;

struct Builder {
  Groups local, from_level, to_shell;

  void Add(Box const& region, int q, bool reentry, int level_index,
           int shell_index, DistributionFab const& level,
           DistributionFab const& shell) {
    int const owner = level.DistributionMap()[level_index];
    int const consumer = shell.DistributionMap()[shell_index];
    int const rank = ParallelDescriptor::MyProc();
    if (owner != rank && consumer != rank)
      return;
    auto& tiles = owner == consumer ? local[rank]
                  : owner == rank   ? from_level[consumer]
                                    : to_shell[owner];
    auto const lo = region.smallEnd();
    int const fine_local = owner == rank ? level.localindex(level_index) : -1;
    int const shell_local =
        consumer == rank ? shell.localindex(shell_index) : -1;
    Long const cells = region.numPts();
    for (Long first = 0; first < cells; first += tile_size) {
      tiles.push_back(
          {0,
           first,
           {lo[0], lo[1], lo[2]},
           region.length(0),
           region.length(1),
           static_cast<int>(std::min<Long>(cells - first, tile_size)),
           fine_local,
           shell_local,
           q,
           reentry});
    }
  }
};

// Both endpoints enumerate intersections in the same global box order.
auto Intersections(BoxArray const& boxes, Box const& region) {
  auto hits = boxes.intersections(region);
  std::sort(hits.begin(), hits.end(),
            [](auto const& a, auto const& b) { return a.first < b.first; });
  return hits;
}

enum class Operation { Local, Pack, Unpack };

template <Operation Op>
void Copy(Gpu::DeviceVector<Tile> const& tiles, FineTransfer phase,
          DistributionFab& level, DistributionFab& shell, Population* buffer) {
  if (tiles.empty())
    return;
  auto const* jobs = tiles.data();
  auto const level_fields = level.arrays();
  auto const shell_fields = shell.arrays();
  // Stencil tables are captured by value, independent of the current AA parity.
  GpuArray<IntVect, d3q19::ndir> shifts;
  GpuArray<int, d3q19::ndir> opposite;
  for (int q = 0; q < d3q19::ndir; ++q) {
    shifts[q] = IntVect(AMREX_D_DECL(d3q19::cx[q], d3q19::cy[q], d3q19::cz[q]));
    opposite[q] = d3q19::opposite[q];
  }
  ParallelFor<tile_size>(
      Long(tiles.size()) * tile_size,
      [=] AMREX_GPU_DEVICE(Long thread) noexcept {
        auto const& tile = jobs[thread / tile_size];
        int const lane = static_cast<int>(thread % tile_size);
        if (lane >= tile.count)
          return;
        Long const cell = tile.first + lane;
        IntVect const b(
            AMREX_D_DECL(tile.lo[0] + int(cell % tile.nx),
                         tile.lo[1] + int((cell / tile.nx) % tile.ny),
                         tile.lo[2] + int(cell / (Long(tile.nx) * tile.ny))));
        int const q = tile.q;
        auto const a = b - shifts[q];
        Long const index = tile.offset + lane;
        bool const incoming = phase == FineTransfer::ShiftedRestriction ||
                              phase == FineTransfer::HalfIncoming ||
                              phase == FineTransfer::FullIncoming;
        Population value;
        if (Op == Operation::Unpack) {
          value = buffer[index];
        } else if (incoming) {
          value = shell_fields[tile.shell_box](b, q);
        } else {
          auto const src = level_fields[tile.level_box];
          value =
              phase == FineTransfer::Snapshot ? src(a, opposite[q]) : src(b, q);
        }
        if (Op == Operation::Pack) {
          buffer[index] = value;
        } else if (incoming) {
          auto const dst = level_fields[tile.level_box];
          if (phase == FineTransfer::HalfIncoming)
            dst(b, q) = value;
          else
            dst(a, opposite[q]) = value;
        } else {
          auto const target = phase == FineTransfer::Snapshot && !tile.reentry
                                  ? b + shifts[q]
                                  : b;
          shell_fields[tile.shell_box](target, q) = value;
        }
      });
}
} // namespace

FineInterfaceExchange::FineInterfaceExchange(
    DistributionFab const& level, DistributionFab const& shell,
    DistributionFab const& parent, DistributionFab const& coarse_shell) {
  auto const& valid = level.boxArray();
  auto const& exterior = shell.boxArray();
  // Every local endpoint has its valid origin at most two cells away.
  // Enumerate only those candidates, preserving the same global order on peers.
  std::vector<int> candidates(level.IndexArray().begin(),
                              level.IndexArray().end());
  for (int index : shell.IndexArray())
    for (auto const& hit : valid.intersections(amrex::grow(exterior[index], 2)))
      candidates.push_back(hit.first);
  std::sort(candidates.begin(), candidates.end());
  candidates.erase(std::unique(candidates.begin(), candidates.end()),
                   candidates.end());
  Builder snapshot, crossing;
  for (int q = 1; q < d3q19::ndir; ++q) {
    IntVect const shift(AMREX_D_DECL(d3q19::cx[q], d3q19::cy[q], d3q19::cz[q]));
    for (int i : candidates) {
      Box shifted = valid[i];
      shifted.shift(shift);
      for (auto const& [middle, region] : Intersections(exterior, shifted)) {
        crossing.Add(region, q, false, i, middle, level, shell);
        Box end = region;
        end.shift(shift);
        Long assigned = 0;
        // C outside: restriction reads the first population at C. C inside:
        // the interpolation job at B forwards it into C only at full time.
        // These writes cannot collide: the preceding cell is respectively
        // outside or inside the level coverage.
        for (auto const& [target, part] : Intersections(exterior, end)) {
          Box b = part;
          b.shift(-shift);
          snapshot.Add(b, q, false, i, target, level, shell);
          assigned += part.numPts();
        }
        for (auto const& hit : Intersections(valid, end)) {
          Box b = hit.second;
          b.shift(-shift);
          snapshot.Add(b, q, true, i, middle, level, shell);
          assigned += b.numPts();
        }
        AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
            assigned == region.numPts(),
            "Incomplete two-step level interface route.");
      }
    }
  }
  auto upload = [](Groups& groups, Batch& batch) {
    std::vector<Tile> tiles;
    for (auto& [rank, list] : groups) {
      Long const start = batch.size;
      for (auto& tile : list) {
        tile.offset = batch.size;
        batch.size += tile.count;
        tiles.push_back(tile);
      }
      if (rank != ParallelDescriptor::MyProc())
        batch.peers.push_back({rank, start, batch.size - start});
    }
    batch.tiles.resize(tiles.size());
    if (!tiles.empty())
      Gpu::copy(Gpu::hostToDevice, tiles.begin(), tiles.end(),
                batch.tiles.begin());
    groups.clear();
  };
  auto build = [&](Builder& builder, Plan& plan) {
    upload(builder.local, plan.local);
    upload(builder.from_level, plan.from_level);
    upload(builder.to_shell, plan.to_shell);
  };
  build(snapshot, m_snapshot);
  build(crossing, m_crossing);
  // For a shell cell B the shifted AA destination is A=B-e_q.
  // The same reverse copy as FullIncoming writes A,opposite[q].
  Builder shifted, coarse;
  // Only enumerate shell segments within reach of a local endpoint.
  candidates.assign(coarse_shell.IndexArray().begin(),
                    coarse_shell.IndexArray().end());
  for (int i : parent.IndexArray())
    for (auto const& hit : coarse_shell.boxArray().intersections(
             amrex::grow(parent.boxArray()[i], 2)))
      candidates.push_back(hit.first);
  std::sort(candidates.begin(), candidates.end());
  candidates.erase(std::unique(candidates.begin(), candidates.end()),
                   candidates.end());
  for (int index : candidates) {
    auto const region = coarse_shell.boxArray()[index];
    for (auto const& [parent_index, overlap] :
         Intersections(parent.boxArray(), amrex::grow(region, 2))) {
      if (parent.localindex(parent_index) < 0 &&
          coarse_shell.localindex(index) < 0)
        continue;
      for (int q = 0; q < d3q19::ndir; ++q) {
        IntVect const shift(
            AMREX_D_DECL(d3q19::cx[q], d3q19::cy[q], d3q19::cz[q]));
        // In storage component q, all donors lie between B and B+e_q
        // for either AA parity. A diagonal can also use the mixed offsets.
        // Enlarge by one axial neighbor for centered shell differences.
        Box donors = region;
        donors.shift(shift);
        donors.minBox(region);
        Box needed = amrex::grow(donors, 1) & overlap;
        if (needed.ok())
          coarse.Add(needed, q, false, parent_index, index, parent,
                     coarse_shell);
        Box sources = overlap;
        sources.shift(shift);
        sources &= region;
        if (sources.ok())
          shifted.Add(sources, q, false, parent_index, index, parent,
                      coarse_shell);
      }
    }
  }
  for (int index : coarse_shell.IndexArray())
    m_shell_cells += coarse_shell.boxArray()[index].numPts();
  build(shifted, m_shifted);
  build(coarse, m_coarse);
  // The crossing plan runs in both directions; all phases reuse the buffers.
  Long const largest =
      std::max(m_crossing.from_level.size, m_crossing.to_shell.size);
  m_send.resize(std::max({largest, m_snapshot.from_level.size,
                          m_shifted.to_shell.size, m_coarse.from_level.size}));
  m_receive.resize(
      std::max({largest, m_snapshot.to_shell.size, m_shifted.from_level.size,
                m_coarse.to_shell.size}));
  m_host_send.resize(m_send.size());
  m_host_receive.resize(m_receive.size());
}

void FineInterfaceExchange::Transfer(FineTransfer phase, DistributionFab& level,
                                     DistributionFab& shell) {
  auto const& plan = phase == FineTransfer::CoarseSnapshot       ? m_coarse
                     : phase == FineTransfer::ShiftedRestriction ? m_shifted
                     : phase == FineTransfer::Snapshot           ? m_snapshot
                                                                 : m_crossing;
  bool const reverse = phase == FineTransfer::ShiftedRestriction ||
                       phase == FineTransfer::HalfIncoming ||
                       phase == FineTransfer::FullIncoming;
  auto const& send = reverse ? plan.to_shell : plan.from_level;
  auto const& receive = reverse ? plan.from_level : plan.to_shell;
  int const tag = ParallelDescriptor::SeqNum();
  auto const comm = ParallelContext::CommunicatorSub();
  m_requests.clear();
  auto post = [&](Batch const& batch, bool sending) {
    for (auto const& peer : batch.peers) {
      auto const rank = ParallelContext::global_to_local_rank(peer.rank);
      for (Long first = 0; first < peer.count;) {
        int const count = static_cast<int>(std::min<Long>(
            peer.count - first, std::numeric_limits<int>::max()));
        Long const offset = peer.offset + first;
        if (sending)
          m_requests.push_back(ParallelDescriptor::Asend(
              m_host_send.data() + offset, count, rank, tag, comm));
        else
          m_requests.push_back(ParallelDescriptor::Arecv(
              m_host_receive.data() + offset, count, rank, tag, comm));
        first += count;
      }
    }
  };
  post(receive, false);
  auto const receives = m_requests.size();
  if (send.size) {
    Copy<Operation::Pack>(send.tiles, phase, level, shell, m_send.data());
    Gpu::copy(Gpu::deviceToHost, m_send.begin(), m_send.begin() + send.size,
              m_host_send.begin());
    post(send, true);
  }
  Copy<Operation::Local>(plan.local.tiles, phase, level, shell, nullptr);
  for (auto& message : m_requests)
    message.wait();
  if (receive.size) {
    Gpu::copyAsync(Gpu::hostToDevice, m_host_receive.begin(),
                   m_host_receive.begin() + receive.size, m_receive.begin());
    Copy<Operation::Unpack>(receive.tiles, phase, level, shell,
                            m_receive.data());
  }
  Gpu::streamSynchronize();
  if (auto* stats = profile::current) {
    if (phase == FineTransfer::CoarseSnapshot ||
        phase == FineTransfer::ShiftedRestriction) {
      if (phase == FineTransfer::CoarseSnapshot)
        stats->shell_updates += m_shell_cells;
      stats->parent_send_bytes += send.size * sizeof(Population);
      stats->parent_recv_bytes += receive.size * sizeof(Population);
      stats->parent_local_bytes += plan.local.size * sizeof(Population);
      stats->parent_messages += m_requests.size() - receives;
      stats->parent_recv_messages += receives;
      return;
    }
    stats->interface_send_bytes += send.size * sizeof(Population);
    stats->interface_recv_bytes += receive.size * sizeof(Population);
    stats->interface_local_bytes += plan.local.size * sizeof(Population);
    stats->interface_messages += m_requests.size() - receives;
    stats->interface_recv_messages += receives;
  }
}
} // namespace lbm3d::detail
