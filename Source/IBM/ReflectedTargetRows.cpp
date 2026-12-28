#include "ReflectedTargetRows.H"

#include "MpiOffsets.H"
#include "ReflectedTargetRoutes.H"
#include <ArchiveCollectives.H>
#include <BlockCellLookup.H>
#include <GridQuery.H>
#include <LatticeShift.H>

#include <D3Q19.H>
#include <SurfelData.H>

#include <AMReX.H>
#include <AMReX_BoxArray.H>
#include <AMReX_DistributionMapping.H>
#include <AMReX_Geometry.H>
#include <AMReX_IntVect.H>
#include <AMReX_ParallelDescriptor.H>
#if LBM_ENABLE_TEST_HOOKS
#include <AMReX_ParmParse.H>
#include <AMReX_Print.H>
#endif

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstddef>
#include <iomanip>
#include <iterator>
#include <limits>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <string>
#include <tuple>
#include <unordered_map>
#include <utility>

namespace lbm3d::ibm {
namespace {

using CellIndex = case_io::CellIndex;
using SlotKey = std::pair<CellIndex, int>;

// A predecessor is at most one cell away before periodic wrapping. The
// last halo stays hot even if the shared setup table has filled up.
class PredecessorLookup {
  amrex::BoxArray const& m_boxes;
  grid::CellLookup m_fallback;
  ReflectedRowInputs::Neighborhoods* m_shared;
  grid::Hits m_scratch;
  grid::Hits const* m_neighbors = nullptr;
#if LBM_ENABLE_TEST_HOOKS
  std::size_t m_searches = 0, m_reuses = 0;
#endif
  amrex::Box m_home;
  int m_id = -1, m_cached = -1;

  grid::Hits const& Neighbors() {
    if (m_shared) {
      auto const found = m_shared->find(m_id);
      if (found != m_shared->end()) {
#if LBM_ENABLE_TEST_HOOKS
        ++m_reuses;
#endif
        return found->second;
      }
    }
#if LBM_ENABLE_TEST_HOOKS
    ++m_searches;
#endif
    grid::Neighbors(m_boxes, m_id, 1, m_scratch);
    // A uniform one-cell halo intersects at most 27 boxes. Leave larger
    // fragmented neighborhoods in scratch and bound retained capacity.
    if (m_shared && m_shared->size() < 64 && m_scratch.capacity() <= 32)
      return m_shared->emplace(m_id, std::move(m_scratch)).first->second;
    return m_scratch;
  }

public:
  PredecessorLookup(amrex::BoxArray const& boxes,
                    ReflectedRowInputs::Neighborhoods* shared)
      : m_boxes(boxes), m_fallback(boxes), m_shared(shared) {}

#if LBM_ENABLE_TEST_HOOKS
  void Report(bool even) const {
    bool enabled = false;
    if (!m_shared || !amrex::ParmParse("lbm3d").query("mpi_profile", enabled) ||
        !enabled)
      return;
    std::size_t bytes = 0;
    for (auto const& entry : *m_shared)
      bytes += entry.second.capacity() * sizeof(grid::Hits::value_type);
    amrex::AllPrint() << "LBM_IBM_NEIGHBORS rank="
                      << amrex::ParallelDescriptor::MyProc() << " even=" << even
                      << " searches=" << m_searches << " reuses=" << m_reuses
                      << " boxes=" << m_shared->size()
                      << " capacity_bytes=" << bytes << '\n';
  }
#endif

  void Bind(int id) {
    m_id = id >= 0 && id < m_boxes.size() ? id : -1;
    if (m_id >= 0)
      m_home = m_boxes[m_id];
  }

  int FindOwner(CellIndex const& cell,
                amrex::DistributionMapping const& mapping) {
    amrex::IntVect const iv(cell);
    if (m_id >= 0) {
      if (m_home.contains(iv))
        return mapping[m_id];
      if (m_cached != m_id) {
        for (int d = 0; d < 3; ++d)
          if (m_home.smallEnd(d) == std::numeric_limits<int>::min() ||
              m_home.bigEnd(d) == std::numeric_limits<int>::max())
            return m_fallback.FindOwner(cell, mapping);
        m_neighbors = &Neighbors();
        m_cached = m_id;
      }
      for (auto const& [id, region] : *m_neighbors)
        if (region.contains(iv))
          return mapping[id];
    }
    // Missing hint, sparse hole or periodic image outside the cached halo.
    return m_fallback.FindOwner(cell, mapping);
  }
};

struct RowKey {
  CellIndex target;
  int direction;
};

template <typename T>
std::vector<T> ExchangeRecords(detail::RankedRecords<T> outgoing) {
  std::vector<T> send_values;
  auto const send_offsets =
      detail::GroupByRank(std::move(outgoing), send_values);
  auto const receive_offsets = detail::ReceiveOffsets(
      send_offsets, "Received reflected target rows exceed MPI count range.");
  return detail::ExchangePayload(send_values, send_offsets, receive_offsets);
}

// A remote query is always a target on even steps and a predecessor on odd
// steps. Keep the grouped row indices local. One reply per cell, in the
// exact request order within each peer, permits reversing the same offsets.
template <class Read>
auto ExchangeVolumes(detail::RankedRecords<int> queries,
                     std::vector<ReflectedTargetRow> const& rows,
                     bool old_step_even, std::vector<int>& indices, Read read) {
  using Reply = decltype(read(CellIndex{}));
  auto const send = detail::GroupByRank(std::move(queries), indices);
  auto const receive = detail::ReceiveOffsets(
      send, "Received reflected volume queries exceed MPI count range.");
  std::vector<Reply> replies;
  {
    std::vector<CellIndex> cells;
    cells.reserve(indices.size());
    for (int i : indices)
      cells.push_back(old_step_even ? rows[i].target_cell
                                    : rows[i].implicit_predecessor_cell);
    auto const requests = detail::ExchangePayload(cells, send, receive);
    std::vector<CellIndex>().swap(cells);
    replies.reserve(requests.size());
    for (auto const& cell : requests)
      replies.push_back(read(cell));
  }
  return detail::ExchangePayload(replies, receive, send);
}

bool MakeSlot(RowKey const& key, amrex::Geometry const& geometry,
              bool old_step_even, SlotKey& slot) {
  return ReflectedSlot(key.target, key.direction, geometry, old_step_even,
                       slot.first, slot.second);
}

std::vector<double> SourceRouteVolumes(
    std::vector<case_io::TransportSourceData> const& local_sources,
    std::vector<ReflectedTargetRoute> const& source_routes) {
  // Standalone plans may supply paths out of order or independently
  // constructed routes. Match every key and check both directions.
  auto const route_key = [](ReflectedTargetRoute const& r) {
    return std::tie(r.source_cell, r.incoming_direction, r.target_cell,
                    r.outgoing_direction);
  };
  auto route = source_routes.begin();
  std::vector<double> volumes(source_routes.size());
  std::vector<bool> seen(source_routes.size());
  for (auto const& source : local_sources) {
    for (auto const& target : source.targets) {
      auto const key = std::tie(source.source_cell, source.incoming_direction,
                                target.target_cell, target.outgoing_direction);
      if (route != source_routes.end() && route_key(*route) != key)
        ++route;
      if (route == source_routes.end() || route_key(*route) != key) {
        route = std::lower_bound(
            source_routes.begin(), source_routes.end(), key,
            [&](auto const& r, auto const& k) { return route_key(r) < k; });
        AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
            route != source_routes.end() && route_key(*route) == key,
            "Reflected source routes and target row volumes differ.");
      }
      auto const slot = route - source_routes.begin();
      volumes[slot] += target.moment.volume;
      seen[slot] = true;
    }
  }
  AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
      std::all_of(seen.begin(), seen.end(), [](bool v) { return v; }),
      "Reflected target route lacks its source volume.");
  return volumes;
}

} // namespace

ReflectedRowInputs::ReflectedRowInputs(
    std::vector<case_io::TransportSourceData> const& local_sources,
    std::vector<SurfelBoxData> const& local_surfel_boxes,
    ReflectedTargetRoutes const& routes, amrex::BoxArray const& boxes,
    amrex::DistributionMapping const& mapping)
    : ReflectedRowInputs(
          detail::LocalReflectedSources(local_sources, boxes, mapping),
          local_surfel_boxes, {}) {
  source_route_volumes =
      SourceRouteVolumes(local_sources, routes.SourceRoutes());
}

ReflectedRowInputs::ReflectedRowInputs(
    detail::LocalReflectedSources const& local,
    std::vector<SurfelBoxData> const& local_surfel_boxes,
    std::vector<double> volumes)
    : source_route_volumes(std::move(volumes)) {
  auto const& boxes = local.boxes;
  auto const& mapping = local.mapping;
  int const my_rank = amrex::ParallelDescriptor::MyProc();
  grid::BlockCellLookup fluid_lookup(boxes);
  std::size_t fluid_count = 0;
  for (auto const& box : local_surfel_boxes)
    fluid_count += box.fluid_cells.size();
  if (fluid_count)
    local_fluids.reserve(fluid_count);
  for (auto const& box : local_surfel_boxes) {
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
        box.box_id >= 0 && std::size_t(box.box_id) < boxes.size() &&
            mapping[box.box_id] == my_rank,
        "Reflected row fluid box must belong to this rank.");
    fluid_lookup.Bind(box.box_id);
    for (auto const& fluid : box.fluid_cells) {
      int const id = fluid_lookup.Find(fluid.cell);
      AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
          id >= 0 && mapping[id] == my_rank &&
              local_fluids.emplace(fluid.cell, Fluid{fluid.volume, id}).second,
          "Reflected fluid volume must have one valid-cell owner.");
    }
  }
  // Consecutive directions share a lookup. Standalone records may repeat
  // a source nonconsecutively, so always merge into its existing entry.
  auto current = requests.end();
  for (auto const& source : local.records) {
    if (current == requests.end() || current->first != source.source_cell)
      current = requests.try_emplace(source.source_cell).first;
    current->second.source.Add(source.incoming_direction);
  }
}

ReflectedRowInputs::Candidates
ReflectedRowInputs::BaseCandidates(amrex::Geometry const& geometry,
                                   amrex::BoxArray const& boxes) const {
  struct Proposal {
    ReflectedPopulationGather::DirectionMask directions;
    int grid = -1;
  };
  std::unordered_map<amrex::IntVect, Proposal, amrex::IntVect::hasher>
      candidate_rows;
  candidate_rows.reserve(local_fluids.size());
  for (auto const& [cell, masks] : requests) {
    // The fluid pass also handles requests from recorded cells.
    if (local_fluids.contains(cell))
      continue;
    for (int q = 1; q < d3q19::ndir; ++q) {
      CellIndex successor{};
      if ((masks.source.Bits() & (1 << q)) &&
          ShiftCell(cell, q, 1, geometry, successor))
        candidate_rows[amrex::IntVect(successor)].directions.Add(q);
    }
  }
  for (auto const& [cell, fluid] : local_fluids) {
    auto& base = candidate_rows[amrex::IntVect(cell)];
    base.grid = fluid.grid;
    for (int q = 1; q < d3q19::ndir; ++q) {
      CellIndex successor{};
      if (ShiftCell(cell, q, 1, geometry, successor)) {
        // Both directions between known local solids have zero implicit
        // and target volume. Explicit routes still enter each AA audit.
        if (fluid.volume == 0.) {
          auto const other = local_fluids.find(successor);
          if (other != local_fluids.end() && other->second.volume == 0.)
            continue;
        }
        auto& next = candidate_rows[amrex::IntVect(successor)];
        next.directions.Add(q);
        if (next.grid < 0)
          next.grid = fluid.grid;
      }
      // Pair the reverse arrival with this link, even at a physical edge.
      base.directions.Add(d3q19::opposite[q]);
    }
  }
  Candidates result;
  result.reserve(candidate_rows.size());
  for (auto const& [target, proposal] : candidate_rows) {
    if (!proposal.directions.Bits())
      continue;
    result.push_back({{target[0], target[1], target[2]},
                      proposal.directions,
                      proposal.grid});
  }
  decltype(candidate_rows)().swap(candidate_rows);
  // Overlay searches and row messages use the original CellIndex order.
  std::sort(result.begin(), result.end(),
            [](auto const& a, auto const& b) { return a.target < b.target; });
  // Verify the source box hint once per unique target. Crossings, periodic
  // images and source-only proposals fall back to the valid layout lookup.
  grid::BlockCellLookup lookup(boxes);
  for (auto& row : result) {
    lookup.Bind(row.grid);
    row.grid = lookup.Find(row.target);
  }
  return result;
}

ReflectedTargetRows::ReflectedTargetRows(
    std::vector<case_io::TransportSourceData> const& local_sources,
    std::vector<SurfelBoxData> const& local_surfel_boxes,
    ReflectedTargetRoutes& target_routes, amrex::BoxArray const& boxes,
    amrex::DistributionMapping const& mapping, amrex::Geometry const& geometry,
    bool old_step_even)
    : ReflectedTargetRows(ReflectedRowInputs(local_sources, local_surfel_boxes,
                                             target_routes, boxes, mapping),
                          target_routes, boxes, mapping, geometry,
                          old_step_even) {}

ReflectedTargetRows::ReflectedTargetRows(
    ReflectedRowInputs const& inputs, ReflectedTargetRoutes& target_routes,
    amrex::BoxArray const& boxes, amrex::DistributionMapping const& mapping,
    amrex::Geometry const& geometry, bool old_step_even)
    : ReflectedTargetRows(inputs, target_routes, boxes, mapping, geometry,
                          old_step_even,
                          inputs.BaseCandidates(geometry, boxes)) {}

ReflectedTargetRows::ReflectedTargetRows(
    ReflectedRowInputs const& inputs, ReflectedTargetRoutes& target_routes,
    amrex::BoxArray const& boxes, amrex::DistributionMapping const& mapping,
    amrex::Geometry const& geometry, bool old_step_even,
    ReflectedRowInputs::Candidates const& candidates,
    ReflectedRowInputs::Neighborhoods* neighborhoods) {
  PredecessorLookup predecessors(boxes, neighborhoods);
  auto const& local_fluids = inputs.local_fluids;
  auto const& requests = inputs.requests;
  auto const& source_route_volumes = inputs.source_route_volumes;
  int const ranks = amrex::ParallelDescriptor::NProcs();
  int const my_rank = amrex::ParallelDescriptor::MyProc();
  double const cell_volume =
      geometry.CellSize(0) * geometry.CellSize(1) * geometry.CellSize(2);
  grid::CellLookup lookup(boxes);
  auto const explicit_routes = target_routes.TargetRoutes();
  std::size_t route_index = 0;
  auto append_row = [&](SlotKey const& slot, RowKey const& key) {
    ReflectedTargetRow row;
    row.target_cell = key.target;
    row.outgoing_direction = key.direction;
    row.slot_cell = slot.first;
    row.slot_component = slot.second;
    row.first_route = static_cast<int>(route_index);
    while (route_index < explicit_routes.size()) {
      auto const& route = explicit_routes[route_index];
      if (route.slot_cell != row.slot_cell ||
          route.slot_component != row.slot_component)
        break;
      AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
          route.target_cell == row.target_cell &&
              route.outgoing_direction == row.outgoing_direction,
          "Reflected target route has the wrong physical row.");
      ++route_index;
    }
    row.end_route = static_cast<int>(route_index);
    m_rows.push_back(row);
  };
  // The target and its predecessor can propose the same row from different
  // ranks. Merge only identical rows, in the slot order used by the routes.
  if (old_step_even) {
    // The even AA slot is the predecessor and the opposite component.
    // Check each proposal against its inverse before discarding the physical
    // key. Equal slots then imply identical rows, including periodic wraps.
    auto physical_row = [&](SlotKey const& slot) {
      RowKey key{{}, d3q19::opposite[slot.second]};
      AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
          ShiftCell(slot.first, key.direction, 1, geometry, key.target),
          "Invalid reflected target predecessor.");
      return key;
    };
    std::unordered_map<CellIndex, ReflectedPopulationGather::DirectionMask,
                       ReflectedRowInputs::FluidCellHash>
        slot_masks;
    slot_masks.reserve(local_fluids.size());
    auto add_slot = [&](SlotKey const& slot, RowKey const& key, bool received) {
      auto const row = physical_row(slot);
      AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
          row.target == key.target && row.direction == key.direction,
          "Reflected target row conflicts with its AA slot.");
      // Local proposals were checked by predecessors. A remote cell needs
      // one ownership check, but each component must still invert its slot.
      auto const [it, inserted] = slot_masks.try_emplace(slot.first);
      if (received && inserted)
        AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
            lookup.Owner(slot.first, mapping) == my_rank,
            "Reflected target row reached the wrong AA slot owner.");
      it->second.Add(slot.second);
    };
    detail::RankedRecords<RowKey> row_messages;
    // Explicit slots already belong to this rank. Merge them after the
    // distributed base proposals arrive, without routing them a second time.
    for (auto const& [target, mask, grid_id] : candidates) {
      if (grid_id < 0)
        continue;
      predecessors.Bind(grid_id);
      for (int q = 0; q < d3q19::ndir; ++q) {
        if (!(mask.Bits() & (1 << q)))
          continue;
        RowKey const key{target, q};
        SlotKey slot;
        if (!MakeSlot(key, geometry, old_step_even, slot))
          continue;
        int const owner = predecessors.FindOwner(slot.first, mapping);
        if (owner < 0) {
          auto const fluid = local_fluids.find(key.target);
          AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
              fluid != local_fluids.end() && fluid->second.volume == 0.0,
              "Positive reflected target lacks a valid AA slot.");
          continue;
        }
        if (owner == my_rank)
          add_slot(slot, key, false);
        else
          row_messages.emplace_back(owner, key);
      }
    }
    {
      auto const received_rows = ExchangeRecords(std::move(row_messages));
      for (RowKey const& key : received_rows) {
        SlotKey slot;
        AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
            MakeSlot(key, geometry, old_step_even, slot),
            "Reflected target row reached the wrong AA slot owner.");
        add_slot(slot, key, true);
      }
    }
    // Explicit paths are already ordered by slot. Merge only the component
    // bits here. append_row still validates and retains every physical path.
    for (std::size_t i = 0; i < explicit_routes.size();) {
      auto const& cell = explicit_routes[i].slot_cell;
      ReflectedPopulationGather::DirectionMask mask;
      do {
        mask.Add(explicit_routes[i++].slot_component);
      } while (i < explicit_routes.size() &&
               explicit_routes[i].slot_cell == cell);
      slot_masks[cell].Merge(mask);
    }
    // Sort one record per predecessor. Increasing component bits recover
    // the original lexicographic slot order without storing expanded keys.
    std::vector<std::pair<CellIndex, unsigned>> even_cells;
    even_cells.reserve(slot_masks.size());
    auto const limit = std::min(m_rows.max_size(),
                                std::size_t(std::numeric_limits<int>::max()));
    std::size_t count = 0;
    for (auto const& [cell, mask] : slot_masks) {
      auto const bits = static_cast<unsigned>(mask.Bits());
      auto const width = std::size_t(std::popcount(bits));
      AMREX_ALWAYS_ASSERT_WITH_MESSAGE(width <= limit - count,
                                       "Too many reflected even target rows.");
      count += width;
      even_cells.emplace_back(cell, bits);
    }
    decltype(slot_masks)().swap(slot_masks);
    std::sort(even_cells.begin(), even_cells.end());
    m_rows.reserve(count);
    for (auto const& [cell, mask] : even_cells) {
      for (auto bits = mask; bits; bits &= bits - 1) {
        SlotKey const slot{cell, std::countr_zero(bits)};
        append_row(slot, physical_row(slot));
      }
    }
    AMREX_ALWAYS_ASSERT(m_rows.size() == count);
  } else {
    struct OddProposal {
      CellIndex target;
      int directions;
    };
    std::vector<OddProposal> local;
    detail::RankedRecords<OddProposal> odd_messages;
    auto propose = [&](CellIndex const& target, int bits, int owner) {
      if (owner == my_rank)
        local.push_back({target, bits});
      else
        odd_messages.emplace_back(owner, OddProposal{target, bits});
    };
    // Only discovery uses the union. Keep every route for the volume audit.
    auto visit_targets = [&](auto visit) {
      for (std::size_t i = 0; i < explicit_routes.size();) {
        auto const& target = explicit_routes[i].target_cell;
        ReflectedPopulationGather::DirectionMask directions;
        do {
          directions.Add(explicit_routes[i].outgoing_direction);
          ++i;
        } while (i < explicit_routes.size() &&
                 explicit_routes[i].target_cell == target);
        visit(target, directions.Bits());
      }
    };
    // Odd slots are physical targets. BindSlots already checked that all
    // explicit targets are local. Merge both ordered sequences on the fly.
    auto base = candidates.begin();
    auto emit_base = [&] {
      if (base->grid >= 0)
        propose(base->target, base->directions.Bits(), mapping[base->grid]);
      ++base;
    };
    visit_targets([&](CellIndex const& target, int bits) {
      while (base != candidates.end() && base->target < target)
        emit_base();
      if (base != candidates.end() && base->target == target) {
        AMREX_ALWAYS_ASSERT(base->grid >= 0 && mapping[base->grid] == my_rank);
        bits |= base->directions.Bits();
        ++base;
      }
      propose(target, bits, my_rank);
    });
    while (base != candidates.end())
      emit_base();
    auto received = ExchangeRecords(std::move(odd_messages));
    for (auto const& row : received) {
      auto const bits = static_cast<unsigned>(row.directions);
      AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
          bits && bits < (1u << d3q19::ndir),
          "Invalid reflected odd direction mask or proposal count.");
    }
    auto by_target = [](OddProposal const& a, OddProposal const& b) {
      return a.target < b.target;
    };
    AMREX_ASSERT(std::is_sorted(local.begin(), local.end(), by_target));
    if (!std::is_sorted(received.begin(), received.end(), by_target))
      std::sort(received.begin(), received.end(), by_target);
    // Merge masks directly from both ordered ranges. Count the final rows
    // before expanding directions, without a per-direction key array.
    auto visit_merged = [&](auto emit) {
      auto a = local.begin();
      auto b = received.begin();
      while (a != local.end() || b != received.end()) {
        auto const& target =
            b == received.end() || (a != local.end() && a->target < b->target)
                ? a->target
                : b->target;
        bool const known_local = a != local.end() && a->target == target;
        int bits = 0;
        while (a != local.end() && a->target == target)
          bits |= (a++)->directions;
        while (b != received.end() && b->target == target)
          bits |= (b++)->directions;
        emit(target, static_cast<unsigned>(bits), known_local);
      }
    };
    auto const limit = std::min(m_rows.max_size(),
                                std::size_t(std::numeric_limits<int>::max()));
    std::size_t count = 0;
    // Local candidates and bound explicit routes already prove ownership.
    // Validate remote-only targets once during the count, before expansion.
    visit_merged([&](CellIndex const& target, unsigned bits, bool known_local) {
      AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
          known_local || lookup.Owner(target, mapping) == my_rank,
          "Reflected target row reached the wrong AA slot owner.");
      auto const width = std::size_t(std::popcount(bits));
      AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
          width <= limit - count,
          "Invalid reflected odd direction mask or proposal count.");
      count += width;
    });
    m_rows.reserve(count);
    visit_merged([&](CellIndex const& target, unsigned bits, bool) {
      for (; bits; bits &= bits - 1) {
        RowKey const key{target, std::countr_zero(bits)};
        SlotKey slot;
        AMREX_ALWAYS_ASSERT(MakeSlot(key, geometry, old_step_even, slot) &&
                            slot.first == target &&
                            slot.second == key.direction);
        append_row(slot, key);
      }
    });
    AMREX_ALWAYS_ASSERT(m_rows.size() == count);
  }
  AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
      route_index == explicit_routes.size(),
      "Reflected target route lacks a target row.");

  // Consume the borrowed receive buffer before the next phase reuses it.
  auto const routed_volumes = target_routes.RouteHost(
      source_route_volumes.data(), source_route_volumes.size());
  for (auto& row : m_rows) {
    for (int index = row.first_route; index < row.end_route; ++index) {
      row.explicit_volume += routed_volumes[index];
      if (inputs.odd_volumes) {
        auto const& link = explicit_routes[index];
        if (link.incoming_direction != link.outgoing_direction)
          inputs.odd_volumes->push_back(routed_volumes[index]);
      }
    }
  }

  detail::RankedRecords<int> queries;
  AMREX_ALWAYS_ASSERT(m_rows.size() <=
                      std::size_t(std::numeric_limits<int>::max()));
  // Each mask needs one bit per query kind (target and predecessor).
  struct ReplyMasks {
    unsigned char expected{};
    unsigned char seen{};
  };
  std::vector<ReplyMasks> masks(m_rows.size());
  std::vector<unsigned char> fluid_source(inputs.isolate_solid ? m_rows.size()
                                                               : 0);
  struct CellVolume {
    double volume;
    int source_bits;
  };
  auto const read_volume = [&](CellIndex const& cell) {
    auto const found = local_fluids.find(cell);
    return found == local_fluids.end() ? cell_volume : found->second.volume;
  };
  auto const read_predecessor = [&](CellIndex const& cell) {
    auto const source = requests.find(cell);
    int const bits =
        source == requests.end() ? 0 : source->second.source.Bits();
    return CellVolume{read_volume(cell), bits};
  };
  auto const apply_reply = [&](int index, bool predecessor, CellVolume reply) {
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(index >= 0 &&
                                         std::size_t(index) < m_rows.size(),
                                     "Invalid reflected target volume reply.");
    auto& row = m_rows[index];
    int const bit = 1 << predecessor;
    auto& seen = masks[index].seen;
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
        (seen & bit) == 0, "Duplicate reflected target volume reply.");
    seen |= bit;
    if (inputs.isolate_solid && predecessor && reply.volume > 0.)
      fluid_source[index] = 1;
    if (!predecessor) {
      row.target_volume = reply.volume;
    } else if (!(reply.source_bits & (1 << row.outgoing_direction)) &&
               reply.volume > 0.0) {
      row.has_implicit_predecessor = true;
      row.implicit_volume = reply.volume;
    }
  };
  // Even targets index the first row. Odd remote predecessors index the
  // reply buffer, since each direction must check the full source mask.
  std::unordered_map<amrex::IntVect, int, amrex::IntVect::hasher> queried_cells;
  // Seed the even deduplication table with known grid IDs. A negative
  // entry encodes an unvisited grid. First use replaces it with a row.
  // Remote and explicit targets need not appear in the local candidates.
  if (old_step_even && !m_rows.empty()) {
    queried_cells.reserve(candidates.size());
    for (auto const& c : candidates)
      if (c.grid >= 0)
        queried_cells.emplace(amrex::IntVect(c.target), -1 - c.grid);
  }
  std::vector<int> repeated_predecessors;
  // Resolve rank-local volume queries immediately. Remote and local rows
  // share the exact same reply validation and closure audit.
  std::optional<CellIndex> last_predecessor;
  CellVolume cached{};
  auto const request_volume = [&](int owner, int index, bool predecessor) {
    auto const& row = m_rows[index];
    masks[index].expected |= 1 << predecessor;
    if (owner == my_rank) {
      if (!predecessor) {
        apply_reply(index, false, {read_volume(row.target_cell), 0});
      } else if (!old_step_even) {
        auto const value = read_predecessor(row.implicit_predecessor_cell);
        apply_reply(index, true, value);
      } else {
        // Only even rows are sorted by predecessor. Interleaved target
        // queries must leave its volume and full direction mask intact.
        auto const& cell = row.implicit_predecessor_cell;
        if (last_predecessor != cell) {
          cached = read_predecessor(cell);
          last_predecessor = cell;
        }
        apply_reply(index, true, cached);
      }
      return;
    }
    AMREX_ALWAYS_ASSERT(predecessor == !old_step_even);
    if (predecessor) {
      auto const cell = amrex::IntVect(row.implicit_predecessor_cell);
      if (!queried_cells.try_emplace(cell, -1).second) {
        repeated_predecessors.push_back(index);
        return;
      }
    }
    queries.emplace_back(owner, index);
  };
  auto const replay_target = [&](std::size_t i, std::size_t first) {
    AMREX_ALWAYS_ASSERT(first < i && (masks[first].seen & 1) &&
                        m_rows[first].target_cell == m_rows[i].target_cell);
    masks[i].expected |= 1;
    apply_reply(static_cast<int>(i), false, {m_rows[first].target_volume, 0});
  };
  auto candidate = candidates.begin();
  // Only duplicates of remote even targets must wait for the first reply.
  std::vector<std::pair<int, int>> pending_targets;
  for (std::size_t index = 0; index < m_rows.size(); ++index) {
    auto& row = m_rows[index];
    // Slot binding already established local ownership of the successor
    // on odd steps and of its predecessor on even steps.
    if (old_step_even) {
      auto const [it, inserted] = queried_cells.try_emplace(
          amrex::IntVect(row.target_cell), static_cast<int>(index));
      if (inserted || it->second < 0) {
        int const owner = inserted ? lookup.Owner(row.target_cell, mapping)
                                   : mapping[-1 - it->second];
        it->second = static_cast<int>(index);
        request_volume(owner, static_cast<int>(index), false);
      } else {
        if (masks[it->second].seen & 1)
          replay_target(index, it->second);
        else
          pending_targets.emplace_back(static_cast<int>(index), it->second);
      }
    } else {
      // Odd targets are local and contiguous. The previous row already
      // has its validated target reply, even if its predecessor is remote.
      if (index && m_rows[index - 1].target_cell == row.target_cell) {
        replay_target(index, index - 1);
      } else {
        // Both ranges are in physical target order. A target supplied only
        // by explicit or remote routes may have no local candidate hint.
        while (candidate != candidates.end() &&
               candidate->target < row.target_cell)
          ++candidate;
        predecessors.Bind(candidate != candidates.end() &&
                                  candidate->target == row.target_cell
                              ? candidate->grid
                              : -1);
        request_volume(my_rank, static_cast<int>(index), false);
      }
    }
    CellIndex predecessor = row.slot_cell;
    if (old_step_even || ShiftCell(row.target_cell, row.outgoing_direction, -1,
                                   geometry, predecessor)) {
      int const source_owner =
          old_step_even ? my_rank
                        : predecessors.FindOwner(predecessor, mapping);
      if (source_owner >= 0) {
        row.implicit_predecessor_cell = predecessor;
        request_volume(source_owner, static_cast<int>(index), true);
      }
    }
  }
#if LBM_ENABLE_TEST_HOOKS
  predecessors.Report(old_step_even);
#endif
  if (repeated_predecessors.empty())
    decltype(queried_cells)().swap(queried_cells);
  {
    std::vector<int> indices;
    if (old_step_even) {
      auto const volumes = ExchangeVolumes(std::move(queries), m_rows, true,
                                           indices, read_volume);
      for (std::size_t i = 0; i < volumes.size(); ++i)
        apply_reply(indices[i], false, {volumes[i], 0});
    } else {
      auto const replies = ExchangeVolumes(std::move(queries), m_rows, false,
                                           indices, read_predecessor);
      auto const predecessor_reply = [&](int row) -> int& {
        auto const cell = amrex::IntVect(m_rows[row].implicit_predecessor_cell);
        auto const it = queried_cells.find(cell);
        AMREX_ALWAYS_ASSERT(it != queried_cells.end());
        return it->second;
      };
      for (std::size_t i = 0; i < replies.size(); ++i) {
        apply_reply(indices[i], true, replies[i]);
        if (!repeated_predecessors.empty()) {
          auto& offset = predecessor_reply(indices[i]);
          AMREX_ALWAYS_ASSERT(offset == -1);
          offset = static_cast<int>(i);
        }
      }
      for (int row : repeated_predecessors) {
        int const offset = predecessor_reply(row);
        AMREX_ALWAYS_ASSERT(offset >= 0);
        apply_reply(row, true, replies[offset]);
      }
    }
  }
  for (auto const& [row, first] : pending_targets)
    replay_target(row, first);
  decltype(pending_targets)().swap(pending_targets);
  auto const empty_row = [](ReflectedTargetRow const& row) {
    return row.target_volume == 0.0;
  };
  std::size_t retained = 0;
  std::string mismatch;
  for (std::size_t index = 0; index < m_rows.size(); ++index) {
    auto const& row = m_rows[index];
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
        masks[index].seen == masks[index].expected,
        "Reflected target row lacks a volume or predecessor reply.");
    double const total = row.explicit_volume + row.implicit_volume;
    if (!std::isfinite(row.target_volume) || row.target_volume < 0.0 ||
        !std::isfinite(row.explicit_volume) || row.explicit_volume < 0.0 ||
        !std::isfinite(row.implicit_volume) || row.implicit_volume < 0.0 ||
        !case_io::TargetRowVolumeCloses(total, row.target_volume,
                                        cell_volume)) {
      std::ostringstream message;
      message << std::setprecision(17)
              << "Reflected target row volume mismatch on rank " << my_rank
              << " target=" << row.target_cell[0] << ',' << row.target_cell[1]
              << ',' << row.target_cell[2] << " q=" << row.outgoing_direction
              << " explicit=" << row.explicit_volume
              << " implicit=" << row.implicit_volume
              << " expected=" << row.target_volume;
      mismatch = message.str();
      break;
    }
    // A positive-volume predecessor has already been redirected away
    // from a zero-volume target. Its uncorrected Cartesian AA stream
    // would nevertheless enter the unused solid state. Record only
    // these interface crossings, never an interior or positive target.
    if (inputs.isolate_solid && empty_row(row) && fluid_source[index]) {
      AMREX_ALWAYS_ASSERT(total == 0. && !row.has_implicit_predecessor &&
                          row.first_route == row.end_route);
      blocked.push_back({row.slot_cell, row.slot_component});
    }
    retained += !empty_row(row);
  }
  // Construction is collective. Report the first bad row on every rank so
  // callers can catch the failure without leaving peers in a later MPI call.
  int const failing_rank = case_io::FirstFailure(!mismatch.empty());
  if (failing_rank < ranks)
    throw std::runtime_error(case_io::FailureMessage(failing_rank, mismatch));
  if (retained == m_rows.size())
    return;

  // Both AA plans stay live until writer setup. Only allocate a compact
  // result when it costs at most a quarter of the original row storage.
  if (retained <= m_rows.size() / 4) {
    decltype(masks)().swap(masks);
    decltype(repeated_predecessors)().swap(repeated_predecessors);
    decltype(queried_cells)().swap(queried_cells);
    std::vector<ReflectedTargetRow> compact;
    compact.reserve(retained);
    std::remove_copy_if(m_rows.begin(), m_rows.end(),
                        std::back_inserter(compact), empty_row);
    m_rows.swap(compact);
  } else {
    m_rows.erase(std::remove_if(m_rows.begin(), m_rows.end(), empty_row),
                 m_rows.end());
  }
}

} // namespace lbm3d::ibm
