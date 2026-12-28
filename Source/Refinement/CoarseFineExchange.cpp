#include "CoarseFineExchange.H"
#include <ArrayCapacity.H>
#include <BoundaryPlan.H>
#include <DeviceTable.H>
#include <LBM3D.H>
#include <MpiProfile.H>
#include <AMReX_GpuLaunch.H>
#include <AMReX_ParallelContext.H>
#include <AMReX_Vector.H>

#include <algorithm>
#include <bit>
#include <array>
#include <limits>
#include <map>
#include <utility>
#include <vector>

using namespace amrex;

namespace lbm3d::detail {
namespace {
constexpr int tile_size = CoarseFineExchange::tile_size;
using Tile = CoarseFineExchange::Tile;
using Hits = std::vector<std::pair<int, Box>>;
using Groups = std::map<int, std::vector<Tile>>;

static_assert([] {
  for (int q = 0; q < d3q19::ndir; ++q) {
    for (bool flag : {false, true}) {
      Tile t{};
      t.link = Tile::EncodeLink(d3q19::cx[q], d3q19::cy[q], d3q19::cz[q], flag);
      if (t.Delta(0) != d3q19::cx[q] || t.Delta(1) != d3q19::cy[q] ||
          t.Delta(2) != d3q19::cz[q] || t.Reentry() != flag)
        return false;
    }
  }
  return true;
}());

// Both plans and every direction of an intersection use the same endpoints.
struct Endpoints {
  int level_local, shell_local, peer;

  // A bound endpoint is a local FAB slot or -1-owner for a remote box.
  // Only pairs with at least one local endpoint will emit tiles.
  Endpoints(int level, int shell, int rank)
      : level_local(std::max(level, -1)), shell_local(std::max(shell, -1)),
        peer(level < 0   ? -1 - level
             : shell < 0 ? -1 - shell
                         : rank) {}

  bool Involved() const { return level_local >= 0 || shell_local >= 0; }
};

struct Builder {
  Groups local, from_level, to_shell;

  void Add(Box const& region, int q, bool reentry, Endpoints const& pair) {
    if (!pair.Involved())
      return;
    auto& tiles = pair.level_local < 0   ? to_shell[pair.peer]
                  : pair.shell_local < 0 ? from_level[pair.peer]
                                         : local[pair.peer];
    auto const lo = region.smallEnd();
    Long const cells = region.numPts();
    for (Long first = 0; first < cells; first += tile_size) {
      tiles.push_back(
          {0,
           first,
           {lo[0], lo[1], lo[2]},
           region.length(0),
           region.length(1),
           pair.level_local,
           pair.shell_local,
           static_cast<unsigned char>(std::min<Long>(cells - first, tile_size)),
           static_cast<unsigned char>(q),
           static_cast<unsigned char>(d3q19::opposite[q]),
           Tile::EncodeLink(d3q19::cx[q], d3q19::cy[q], d3q19::cz[q],
                            reentry)});
    }
  }
};

// Both endpoints enumerate intersections in the same global box order.
void SortedIntersections(BoxArray const& boxes, Box const& region, Hits& hits) {
  hits.clear();
  boxes.intersections(region, hits);
  std::sort(hits.begin(), hits.end(),
            [](auto const& a, auto const& b) { return a.first < b.first; });
}

// During the reverse search, retain the origin and its local neighbor.
template <typename Visit>
void RemoteNeighbors(DistributionFab const& origins,
                     DistributionFab const& neighbors, Hits& hits,
                     Visit visit) {
  if (origins.IndexArray().size() == origins.boxArray().size())
    return;
  auto const& owners = origins.DistributionMap();
  int const rank = ParallelDescriptor::MyProc();
  for (int index : neighbors.IndexArray()) {
    hits.clear();
    origins.boxArray().intersections(
        amrex::grow(neighbors.boxArray()[index], 2), hits);
    for (auto const& hit : hits)
      if (owners[hit.first] != rank)
        visit(hit.first, index);
  }
}

enum class Operation { Local, Pack, Unpack };

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE bool
UsesParentShell(FineTransfer phase) noexcept {
  return phase == FineTransfer::CoarseSnapshot ||
         phase == FineTransfer::ShiftedRestriction;
}

template <Operation Op>
void Copy(Gpu::DeviceVector<Tile> const& tiles, FineTransfer phase,
          DistributionFab& level, DistributionFab& shell, Population* buffer) {
  if (tiles.empty())
    return;
  auto const* jobs = tiles.data();
  auto const level_fields = level.arrays();
  auto const shell_fields = shell.arrays();
  ParallelFor<tile_size>(
      Long(tiles.size()) * tile_size,
      [=] AMREX_GPU_DEVICE(Long thread) noexcept {
        auto const& tile = jobs[thread / tile_size];
        int const lane = static_cast<int>(thread % tile_size);
        if (lane >= tile.count)
          return;
        IntVect const b = tile.Cell(lane);
        int const q = tile.q;
        int const shell_q = UsesParentShell(phase) ? q : FineStageComponent(q);
        IntVect const shift(tile.Delta(0), tile.Delta(1), tile.Delta(2));
        auto const a = b - shift;
        Long const index = tile.offset + lane;
        bool const incoming = ToLevel(phase);
        Population value;
        if (Op == Operation::Unpack) {
          value = buffer[index];
        } else if (incoming) {
          value = shell_fields[tile.shell_box](b, shell_q);
        } else {
          auto const src = level_fields[tile.level_box];
          value = phase == FineTransfer::Snapshot ? src(a, tile.opposite)
                                                  : src(b, q);
        }
        if (Op == Operation::Pack) {
          buffer[index] = value;
        } else if (incoming) {
          auto const dst = level_fields[tile.level_box];
          if (phase == FineTransfer::HalfIncoming)
            dst(b, q) = value;
          else
            dst(a, tile.opposite) = value;
        } else {
          auto const target = phase == FineTransfer::Snapshot && !tile.Reentry()
                                  ? b + shift
                                  : b;
          shell_fields[tile.shell_box](target, shell_q) = value;
        }
      });
}
} // namespace

CoarseFineExchange::CoarseFineExchange(DistributionFab const& level,
                                       DistributionFab const& shell,
                                       DistributionFab const& parent,
                                       DistributionFab const& coarse_shell,
                                       PopulationStaging* workspace,
                                       RemoteOrigins origins) {
  int const my_rank = ParallelDescriptor::MyProc();
  auto const bind = [my_rank](DistributionFab const& field, int id) {
    int const owner = field.DistributionMap()[id];
    return owner == my_rank ? field.localindex(id) : -1 - owner;
  };
  auto const& valid = level.boxArray();
  auto const& exterior = shell.boxArray();
  // A two-step route may start or end on this rank. Only remote origins
  // can repeat. Merge them with AMReX's ordered local IDs on the fly.
  Hits hits, endpoints;
  if (!origins) {
    origins.emplace();
    RemoteNeighbors(level, shell, hits,
                    [&](int i, int) { origins->push_back(i); });
  }
  auto& candidates = *origins;
  std::sort(candidates.begin(), candidates.end());
  candidates.erase(std::unique(candidates.begin(), candidates.end()),
                   candidates.end());
  auto const& local = level.IndexArray();
  AMREX_ASSERT(std::is_sorted(local.begin(), local.end()));
  auto local_id = local.begin();
  auto remote_id = candidates.begin();
  Builder snapshot, crossing;
  while (local_id != local.end() || remote_id != candidates.end()) {
    bool const is_local = remote_id == candidates.end() ||
                          (local_id != local.end() && *local_id < *remote_id);
    int const i = is_local ? *local_id++ : *remote_id++;
    // B = A + e_q and C = A + 2e_q both lie in this neighborhood.
    // Clipping either to the sorted hits preserves global shell order.
    Box const origin = valid[i];
    Box const neighborhood = amrex::grow(origin, 2);
    SortedIntersections(exterior, neighborhood, hits);
    if (hits.empty())
      continue;
    // Global order is fixed. Reuse the consumed IDs for bound shell slots
    // so both B and C reuse every lookup without a second neighborhood.
    int const source = bind(level, i);
    for (auto& hit : hits)
      hit.first = bind(shell, hit.first);
    endpoints.clear();
    for (auto const& [middle, overlap] : hits) {
      Endpoints const pair(source, middle, my_rank);
      // Filter only B. A hit two cells away can still be C.
      auto directions = OneStepDirections(origin, overlap) & ~1u;
      for (; directions; directions &= directions - 1) {
        int const q = std::countr_zero(directions);
        IntVect const shift(d3q19::cx[q], d3q19::cy[q], d3q19::cz[q]);
        Box const region = amrex::shift(origin, shift) & overlap;
        if (!region.ok())
          continue;
        crossing.Add(region, q, false, pair);
        Box end = region;
        end.shift(shift);
        // Most normal links end inside the same disjoint shell box.
        if (overlap.contains(end)) {
          snapshot.Add(region, q, false, pair);
          continue;
        }
        Long const cells = region.numPts();
        Long assigned = 0;
        // C outside: restriction reads the first population at C. C inside:
        // the interpolation job at B forwards it into C only at full time.
        // These writes cannot collide: the preceding cell is respectively
        // outside or inside the level coverage.
        for (auto const& [target, candidate] : hits) {
          Box const part = candidate & end;
          if (!part.ok())
            continue;
          Box b = part;
          b.shift(-shift);
          snapshot.Add(b, q, false, Endpoints(source, target, my_rank));
          assigned += part.numPts();
          if (assigned == cells)
            break;
        }
        // Exterior and valid coverage are disjoint. Only an incomplete
        // exterior cover can have a reentry endpoint.
        if (assigned == cells)
          continue;
        // Query valid neighbors only on first reentry. The origin itself
        // guarantees a nonempty result. Clipping preserves global box order.
        if (endpoints.empty())
          SortedIntersections(valid, neighborhood, endpoints);
        for (auto const& hit : endpoints) {
          Box b = hit.second & end;
          if (!b.ok())
            continue;
          b.shift(-shift);
          snapshot.Add(b, q, true, pair);
          assigned += b.numPts();
        }
        AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
            assigned == cells, "Incomplete two-step level interface route.");
      }
    }
  }
  Hits().swap(endpoints);
  Vector<int>().swap(candidates);
  auto upload = [my_rank](Groups& groups, Batch& batch) {
    std::size_t count = 0;
    for (auto& [rank, list] : groups) {
      AMREX_ALWAYS_ASSERT(list.size() <=
                          ArrayCapacity::limit / sizeof(Tile) - count);
      count += list.size();
      Long const start = batch.size;
      for (auto& tile : list) {
        AMREX_ALWAYS_ASSERT(tile.count <=
                            std::numeric_limits<Long>::max() - batch.size);
        tile.offset = batch.size;
        batch.size += tile.count;
      }
      if (rank != my_rank)
        batch.peers.Add(rank, start, batch.size - start);
    }
    if (groups.size() == 1) {
      CopyToDevice(groups.begin()->second, batch.tiles);
    } else if (count) {
      // Scatter the ordered peer spans into one contiguous device table.
      // Keep every source alive until the shared upload stream completes.
      batch.tiles.resize(count, amrex::GrowthStrategy::Exact);
      auto next = batch.tiles.begin();
      for (auto const& group : groups) {
        auto const& list = group.second;
        Gpu::copyAsync(Gpu::hostToDevice, list.begin(), list.end(), next);
        next += list.size();
      }
      Gpu::streamSynchronize();
    }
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
  // A remote shell only needs this rank's parents. Merge these pairs
  // with local shells in global shell order, then global parent order.
  std::vector<std::pair<int, int>> remote;
  RemoteNeighbors(coarse_shell, parent, hits,
                  [&](int i, int j) { remote.emplace_back(i, j); });
  std::sort(remote.begin(), remote.end());
  remote.erase(std::unique(remote.begin(), remote.end()), remote.end());
  auto const& shells = coarse_shell.IndexArray();
  auto own = shells.begin();
  auto next = remote.begin();
  while (own != shells.end() || next != remote.end()) {
    bool const is_remote =
        next != remote.end() && (own == shells.end() || next->first < *own);
    int const index = is_remote ? next->first : *own++;
    auto const region = coarse_shell.boxArray()[index];
    auto const neighborhood = amrex::grow(region, 2);
    // Both endpoints use the global shell, including internal holes.
    // Only shell cells can supply a centered gradient. Bound those reads
    // before accounting for AA streaming, retaining all of region.
    hits.clear();
    coarse_shell.boxArray().intersections(neighborhood, hits);
    Box support = region;
    for (auto const& hit : hits)
      support.minBox(hit.second);
    support &= amrex::grow(region, 1);
    if (is_remote) {
      // The reverse hit clips the shell, not the parent. Reclip the
      // original parent against the expanded shell for both AA plans.
      hits.clear();
      do {
        int const j = next->second;
        hits.emplace_back(j, parent.boxArray()[j] & neighborhood);
        ++next;
      } while (next != remote.end() && next->first == index);
    } else {
      SortedIntersections(parent.boxArray(), neighborhood, hits);
    }
    // The footprint depends on the shell and direction, not the parent
    // intersection. Rest never streams or uses a gradient.
    std::array<Box, d3q19::ndir> donors, footprint;
    footprint[0] = region;
    for (int q = 1; q < d3q19::ndir; ++q) {
      IntVect const delta(d3q19::cx[q], d3q19::cy[q], d3q19::cz[q]);
      donors[q] = amrex::shift(region, delta);
      donors[q].minBox(region);
      footprint[q] = amrex::shift(support, delta);
      footprint[q].minBox(support);
    }
    int const destination = bind(coarse_shell, index);
    for (auto const& [parent_index, overlap] : hits) {
      Endpoints const pair(bind(parent, parent_index), destination, my_rank);
      if (!pair.Involved())
        continue;
      for (int q = 0; q < d3q19::ndir; ++q) {
        IntVect const shift(
            AMREX_D_DECL(d3q19::cx[q], d3q19::cy[q], d3q19::cz[q]));
        // In storage component q, all donors lie between B and B+e_q
        // for either AA parity. A diagonal can also use the mixed offsets.
        // The footprint also includes the supported axial differences.
        Box needed = footprint[q] & overlap;
        // Keep a single rectangular copy per hit. Outside the donor box
        // only a face can contribute an axial slope. Clipping tangentially
        // also drops hits that touch only an edge or corner.
        if (q && needed.ok() && !needed.intersects(donors[q])) {
          for (int d = 0; d < 3; ++d) {
            if (needed.bigEnd(d) < donors[q].smallEnd(d) ||
                needed.smallEnd(d) > donors[q].bigEnd(d)) {
              Box face = donors[q];
              face.grow(d, 1);
              needed &= face;
              break;
            }
          }
        }
        if (needed.ok())
          coarse.Add(needed, q, false, pair);
        Box sources = overlap;
        sources.shift(shift);
        sources &= region;
        if (sources.ok())
          shifted.Add(sources, q, false, pair);
      }
    }
  }
  std::vector<std::pair<int, int>>().swap(remote);
  m_shell_cells = LocalValidCells(coarse_shell);
  build(shifted, m_shifted);
  build(coarse, m_coarse);
  // The crossing plan runs in both directions; all phases reuse the buffers.
  Long const largest =
      std::max(m_crossing.from_level.size, m_crossing.to_shell.size);
  m_staging.Define(
      std::max({largest, m_snapshot.from_level.size, m_shifted.to_shell.size,
                m_coarse.from_level.size}),
      std::max({largest, m_snapshot.to_shell.size, m_shifted.from_level.size,
                m_coarse.to_shell.size}),
      workspace);
  std::size_t requests = 0;
  for (auto const* plan : {&m_snapshot, &m_crossing, &m_coarse, &m_shifted})
    requests = std::max(requests, plan->from_level.peers.Size() +
                                      plan->to_shell.peers.Size());
  m_requests.reserve(requests);
}

void CoarseFineExchange::Transfer(FineTransfer phase, DistributionFab& level,
                                  DistributionFab& shell) {
  auto const& plan = phase == FineTransfer::CoarseSnapshot       ? m_coarse
                     : phase == FineTransfer::ShiftedRestriction ? m_shifted
                     : phase == FineTransfer::Snapshot           ? m_snapshot
                                                                 : m_crossing;
  bool const reverse = ToLevel(phase);
  auto const& send = reverse ? plan.to_shell : plan.from_level;
  auto const& receive = reverse ? plan.from_level : plan.to_shell;
  auto& workspace = m_staging.Active();
  int const tag = ParallelDescriptor::SeqNum();
  m_requests.clear();
  receive.peers.Post(m_requests, workspace.receive.data(), tag,
                     MessageDirection::Receive);
  auto const receives = m_requests.size();
  if (send.size) {
    if (!IsIncoming(phase))
      Copy<Operation::Pack>(send.tiles, phase, level, shell,
                            workspace.device.data());
    Gpu::copy(Gpu::deviceToHost, workspace.device.begin(),
              workspace.device.begin() + send.size, workspace.send.begin());
    send.peers.Post(m_requests, workspace.send.data(), tag,
                    MessageDirection::Send);
  }
  if (!IsIncoming(phase))
    Copy<Operation::Local>(plan.local.tiles, phase, level, shell, nullptr);
  bool const parent = UsesParentShell(phase);
  auto wait = [&](std::size_t begin, std::size_t end) {
    profile::HostTimer const timer(parent ? &profile::Metrics::parent_wait_s
                                          : &profile::Metrics::interface_wait_s,
                                   begin != end);
    for (std::size_t i = begin; i < end; ++i)
      m_requests[i].wait();
  };
  wait(0, receives);
  // The synchronous D2H above released the device staging range. Let
  // unpack proceed while MPI still reads the independent host send buffer.
  if (receive.size) {
    Gpu::copyAsync(Gpu::hostToDevice, workspace.receive.begin(),
                   workspace.receive.begin() + receive.size,
                   workspace.device.begin());
    Copy<Operation::Unpack>(receive.tiles, phase, level, shell,
                            workspace.device.data());
  }
  wait(receives, m_requests.size());
  Gpu::streamSynchronize();
  if (auto* stats = profile::current) {
    if (parent) {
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
