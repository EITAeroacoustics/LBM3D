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

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstddef>
#include <iomanip>
#include <limits>
#include <map>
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

struct RowKey {
  CellIndex target;
  int direction;
};

struct VolumeQuery {
  int row_index;
  int kind; // 0: target volume; 1: predecessor volume and source status.
  CellIndex cell;
};

struct VolumeReply {
  int row_index;
  int kind;
  double volume;
  int source_bits;
};

template <typename T> struct ReceivedRecords {
  std::vector<T> values;
  std::vector<int> send_offsets, receive_offsets;
};

template <typename T, typename Reply = T>
ReceivedRecords<T> ExchangeRecords(detail::RankedRecords<T> outgoing) {
  // Reject either direction's byte count before allocating the payloads.
  constexpr int width = std::max(sizeof(T), sizeof(Reply));
  std::vector<T> send_values;
  auto send_offsets =
      detail::GroupByRank(std::move(outgoing), send_values, width);
  auto receive_offsets = detail::ReceiveOffsets(
      send_offsets, width,
      "Received reflected target rows exceed MPI count range.");
  return {detail::ExchangePayload(send_values, send_offsets, receive_offsets),
          std::move(send_offsets), std::move(receive_offsets)};
}

bool MakeSlot(RowKey const& key, amrex::Geometry const& geometry,
              bool old_step_even, SlotKey& slot) {
  return ReflectedSlot(key.target, key.direction, geometry, old_step_even,
                       slot.first, slot.second);
}

std::vector<double> SourceRouteVolumes(
    std::vector<case_io::TransportSourceData> const& local_sources,
    std::vector<ReflectedTargetRoute> const& source_routes) {
  // The correction visits canonical keys in order, possibly with several
  // paths per key. Standalone plans may supply the same paths out of order.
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
          local_surfel_boxes, routes) {}

ReflectedRowInputs::ReflectedRowInputs(
    detail::LocalReflectedSources const& local,
    std::vector<SurfelBoxData> const& local_surfel_boxes,
    ReflectedTargetRoutes const& routes) {
  auto const& boxes = local.boxes;
  auto const& mapping = local.mapping;
  int const my_rank = amrex::ParallelDescriptor::MyProc();
  grid::BlockCellLookup fluid_lookup(boxes);
  std::size_t fluid_count = 0;
  for (auto const& box : local_surfel_boxes)
    fluid_count += box.fluid_cells.size();
  if (fluid_count)
    local_fluid_volumes.reserve(fluid_count);
  for (auto const& box : local_surfel_boxes) {
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
        box.box_id >= 0 && std::size_t(box.box_id) < boxes.size() &&
            mapping[box.box_id] == my_rank,
        "Reflected row fluid box must belong to this rank.");
    fluid_lookup.Bind(box.box_id);
    for (auto const& fluid : box.fluid_cells) {
      AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
          fluid_lookup.FindOwner(fluid.cell, mapping) == my_rank &&
              local_fluid_volumes.emplace(fluid.cell, fluid.volume).second,
          "Reflected fluid volume must have one valid-cell owner.");
    }
  }
  for (auto const& source : local.records)
    source_masks[source.source_cell].Add(source.incoming_direction);
  source_route_volumes =
      SourceRouteVolumes(local.records, routes.SourceRoutes());
}

ReflectedRowInputs::Candidates
ReflectedRowInputs::BaseCandidates(amrex::Geometry const& geometry,
                                   amrex::BoxArray const& boxes) const {
  std::unordered_map<amrex::IntVect, ReflectedPopulationGather::DirectionMask,
                     amrex::IntVect::hasher>
      candidate_rows;
  candidate_rows.reserve(local_fluid_volumes.size());
  for (auto const& [cell, mask] : source_masks) {
    // Fluid records below already contribute every moving successor.
    if (local_fluid_volumes.contains(cell))
      continue;
    for (int q = 1; q < d3q19::ndir; ++q) {
      CellIndex successor{};
      if ((mask.Bits() & (1 << q)) &&
          ShiftCell(cell, q, 1, geometry, successor))
        candidate_rows[amrex::IntVect(successor)].Add(q);
    }
  }
  for (auto const& [cell, volume] : local_fluid_volumes) {
    (void)volume;
    auto& directions = candidate_rows[amrex::IntVect(cell)];
    for (int q = 1; q < d3q19::ndir; ++q) {
      directions.Add(q);
      CellIndex successor{};
      if (ShiftCell(cell, q, 1, geometry, successor)) {
        candidate_rows[amrex::IntVect(successor)].Add(q);
      }
    }
  }
  Candidates result;
  result.reserve(candidate_rows.size());
  for (auto const& [target, mask] : candidate_rows)
    result.push_back({{target[0], target[1], target[2]}, mask, -1});
  // Overlay searches and row messages use the original CellIndex order.
  std::sort(result.begin(), result.end(),
            [](auto const& a, auto const& b) { return a.target < b.target; });
  // Both phases share the target grid. Even slots can be in adjacent grids.
  grid::CellLookup lookup(boxes);
  for (auto& row : result)
    row.grid = lookup.Find(row.target);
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
    ReflectedRowInputs::Candidates const& candidates) {
  auto const& local_fluid_volumes = inputs.local_fluid_volumes;
  auto const& source_masks = inputs.source_masks;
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
    using SlotRow = std::pair<SlotKey, RowKey>;
    std::vector<SlotRow> even_keys;
    detail::RankedRecords<RowKey> row_messages;
    grid::BlockCellLookup even_slots(boxes);
    // Explicit slots already belong to this rank. Merge them after the
    // distributed base proposals arrive, without routing them a second time.
    for (auto const& [target, mask, grid_id] : candidates) {
      if (grid_id < 0)
        continue;
      even_slots.Bind(grid_id);
      for (int q = 0; q < d3q19::ndir; ++q) {
        if (!(mask.Bits() & (1 << q)))
          continue;
        RowKey const key{target, q};
        SlotKey slot;
        if (!MakeSlot(key, geometry, old_step_even, slot))
          continue;
        int const owner = even_slots.FindOwner(slot.first, mapping);
        if (owner < 0) {
          auto const fluid = local_fluid_volumes.find(key.target);
          AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
              fluid != local_fluid_volumes.end() && fluid->second == 0.0,
              "Positive reflected target lacks a valid AA slot.");
          continue;
        }
        if (owner == my_rank)
          even_keys.emplace_back(slot, key);
        else
          row_messages.emplace_back(owner, key);
      }
    }
    {
      auto const received_rows =
          ExchangeRecords(std::move(row_messages)).values;
      even_keys.reserve(even_keys.size() + received_rows.size());
      for (RowKey const& key : received_rows) {
        SlotKey slot;
        AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
            MakeSlot(key, geometry, old_step_even, slot) &&
                lookup.Owner(slot.first, mapping) == my_rank,
            "Reflected target row reached the wrong AA slot owner.");
        even_keys.emplace_back(slot, key);
      }
    }
    auto const by_slot = [](SlotRow const& left, SlotRow const& right) {
      return left.first < right.first;
    };
    auto const same_slot = [](SlotRow const& left, SlotRow const& right) {
      if (left.first != right.first)
        return false;
      AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
          left.second.target == right.second.target &&
              left.second.direction == right.second.direction,
          "Two reflected target rows address the same AA slot.");
      return true;
    };
    std::sort(even_keys.begin(), even_keys.end(), by_slot);
    even_keys.erase(std::unique(even_keys.begin(), even_keys.end(), same_slot),
                    even_keys.end());
    auto explicit_slot = [&](std::size_t i) {
      auto const& route = explicit_routes[i];
      return SlotKey{route.slot_cell, route.slot_component};
    };
    // Count only missing slots, so many paths into one slot do not inflate
    // the retained row capacity. Both input sequences are in slot order.
    auto base = even_keys.begin();
    std::size_t count = even_keys.size();
    for (std::size_t i = 0; i < explicit_routes.size();) {
      auto const slot = explicit_slot(i);
      while (base != even_keys.end() && base->first < slot)
        ++base;
      count += base == even_keys.end() || base->first != slot;
      do {
        ++i;
      } while (i < explicit_routes.size() && explicit_slot(i) == slot);
    }
    m_rows.reserve(count);
    auto append_explicit = [&] {
      auto const& route = explicit_routes[route_index];
      AMREX_ALWAYS_ASSERT(route.slot_component ==
                          d3q19::opposite[route.outgoing_direction]);
      append_row(explicit_slot(route_index),
                 {route.target_cell, route.outgoing_direction});
    };
    for (auto const& [slot, key] : even_keys) {
      while (route_index < explicit_routes.size() &&
             explicit_slot(route_index) < slot)
        append_explicit();
      // Equal slots consume every physical path, checking the row key.
      append_row(slot, key);
    }
    while (route_index < explicit_routes.size())
      append_explicit();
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
    auto received = ExchangeRecords(std::move(odd_messages)).values;
    for (auto const& row : received) {
      auto const bits = static_cast<unsigned>(row.directions);
      AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
          bits && bits < (1u << d3q19::ndir),
          "Invalid reflected odd direction mask or proposal count.");
    }
    for (auto const& row : received)
      AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
          lookup.Owner(row.target, mapping) == my_rank,
          "Reflected target row reached the wrong AA slot owner.");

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
        int bits = 0;
        while (a != local.end() && a->target == target)
          bits |= (a++)->directions;
        while (b != received.end() && b->target == target)
          bits |= (b++)->directions;
        emit(target, static_cast<unsigned>(bits));
      }
    };
    auto const limit = std::min(m_rows.max_size(),
                                std::size_t(std::numeric_limits<int>::max()));
    std::size_t count = 0;
    visit_merged([&](CellIndex const&, unsigned bits) {
      auto const width = std::size_t(std::popcount(bits));
      AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
          width <= limit - count,
          "Invalid reflected odd direction mask or proposal count.");
      count += width;
    });
    m_rows.reserve(count);
    visit_merged([&](CellIndex const& target, unsigned bits) {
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
    }
  }

  detail::RankedRecords<VolumeQuery> queries;
  AMREX_ALWAYS_ASSERT(m_rows.size() <=
                      std::size_t(std::numeric_limits<int>::max()));
  // Each mask needs one bit per query kind (target and predecessor).
  struct ReplyMasks {
    unsigned char expected{};
    unsigned char seen{};
  };
  std::vector<ReplyMasks> masks(m_rows.size());
  struct CellVolume {
    double volume;
    int source_bits;
  };
  auto const read_cell = [&](VolumeQuery const& query) {
    auto const found = local_fluid_volumes.find(query.cell);
    double const volume =
        found == local_fluid_volumes.end() ? cell_volume : found->second;
    auto const source =
        query.kind == 1 ? source_masks.find(query.cell) : source_masks.end();
    return CellVolume{volume,
                      source == source_masks.end() ? 0 : source->second.Bits()};
  };
  // Even rows are sorted by local predecessor. Interleaved target queries
  // must not replace its volume or the mask used by subsequent directions.
  std::optional<CellIndex> last_predecessor;
  CellVolume cached{};
  auto const lookup_volume = [&](VolumeQuery const& query, bool local = false) {
    CellVolume data;
    if (local && old_step_even && query.kind == 1) {
      if (last_predecessor != query.cell) {
        cached = read_cell(query);
        last_predecessor = query.cell;
      }
      data = cached;
    } else {
      data = read_cell(query);
    }
    return VolumeReply{query.row_index, query.kind, data.volume,
                       data.source_bits};
  };
  auto const apply_reply = [&](VolumeReply const& reply) {
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
        reply.row_index >= 0 && std::size_t(reply.row_index) < m_rows.size() &&
            (reply.kind == 0 || reply.kind == 1),
        "Invalid reflected target volume reply.");
    auto& row = m_rows[reply.row_index];
    int const bit = reply.kind == 0 ? 1 : 2;
    auto& seen = masks[reply.row_index].seen;
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
        (seen & bit) == 0, "Duplicate reflected target volume reply.");
    seen |= bit;
    if (reply.kind == 0) {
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
  std::vector<int> repeated_predecessors;
  // Resolve rank-local volume queries immediately. Remote and local rows
  // share the exact same reply validation and closure audit.
  auto const request_volume = [&](int owner, VolumeQuery const& query) {
    masks[query.row_index].expected |= 1 << query.kind;
    if (owner == my_rank) {
      apply_reply(lookup_volume(query, true));
      return;
    }
    if (!old_step_even) {
      AMREX_ASSERT(query.kind == 1);
      if (!queried_cells.try_emplace(amrex::IntVect(query.cell), -1).second) {
        repeated_predecessors.push_back(query.row_index);
        return;
      }
    }
    queries.emplace_back(owner, query);
  };
  auto const replay_target = [&](std::size_t i, std::size_t first) {
    AMREX_ALWAYS_ASSERT(first < i && (masks[first].seen & 1) &&
                        m_rows[first].target_cell == m_rows[i].target_cell);
    masks[i].expected |= 1;
    apply_reply({static_cast<int>(i), 0, m_rows[first].target_volume, 0});
  };
  grid::BlockCellLookup odd_predecessors(boxes);
  auto candidate = candidates.begin();
  // Only duplicates of remote even targets must wait for the first reply.
  std::vector<std::pair<int, int>> pending_targets;
  for (std::size_t index = 0; index < m_rows.size(); ++index) {
    auto& row = m_rows[index];
    // Slot binding already established local ownership of the successor
    // on odd steps and of its predecessor on even steps.
    bool first;
    if (old_step_even) {
      auto const [it, inserted] = queried_cells.try_emplace(
          amrex::IntVect(row.target_cell), static_cast<int>(index));
      first = inserted;
      if (!first) {
        if (masks[it->second].seen & 1)
          replay_target(index, it->second);
        else
          pending_targets.emplace_back(static_cast<int>(index), it->second);
      }
    } else {
      // Odd targets are local and contiguous. The previous row already
      // has its validated target reply, even if its predecessor is remote.
      first = index == 0 || m_rows[index - 1].target_cell != row.target_cell;
      if (!first) {
        replay_target(index, index - 1);
      } else {
        // Both ranges are in physical target order. A target supplied only
        // by explicit or remote routes may have no local candidate hint.
        while (candidate != candidates.end() &&
               candidate->target < row.target_cell)
          ++candidate;
        odd_predecessors.Bind(candidate != candidates.end() &&
                                      candidate->target == row.target_cell
                                  ? candidate->grid
                                  : -1);
      }
    }
    if (first) {
      int const owner =
          old_step_even ? lookup.Owner(row.target_cell, mapping) : my_rank;
      request_volume(owner, {static_cast<int>(index), 0, row.target_cell});
    }
    CellIndex predecessor = row.slot_cell;
    if (old_step_even || ShiftCell(row.target_cell, row.outgoing_direction, -1,
                                   geometry, predecessor)) {
      int const source_owner =
          old_step_even ? my_rank
                        : odd_predecessors.FindOwner(predecessor, mapping);
      if (source_owner >= 0) {
        row.implicit_predecessor_cell = predecessor;
        request_volume(source_owner, {static_cast<int>(index), 1, predecessor});
      }
    }
  }
  if (repeated_predecessors.empty())
    decltype(queried_cells)().swap(queried_cells);
  {
    auto received_queries =
        ExchangeRecords<VolumeQuery, VolumeReply>(std::move(queries));
    // One reply per query in sender order. Reverse the record offsets even on
    // idle ranks and scale them by the reply width inside ExchangePayload.
    std::vector<VolumeReply> replies;
    replies.reserve(received_queries.values.size());
    for (auto const& query : received_queries.values)
      replies.push_back(lookup_volume(query));
    std::vector<VolumeQuery>().swap(received_queries.values);
    auto const received_replies =
        detail::ExchangePayload(replies, received_queries.receive_offsets,
                                received_queries.send_offsets);
    std::vector<VolumeReply>().swap(replies);
    auto const predecessor_reply = [&](int row) -> int& {
      auto const cell = amrex::IntVect(m_rows[row].implicit_predecessor_cell);
      auto const it = queried_cells.find(cell);
      AMREX_ALWAYS_ASSERT(it != queried_cells.end());
      return it->second;
    };
    for (std::size_t i = 0; i < received_replies.size(); ++i) {
      auto const& reply = received_replies[i];
      apply_reply(reply);
      if (!repeated_predecessors.empty()) {
        auto& offset = predecessor_reply(reply.row_index);
        AMREX_ALWAYS_ASSERT(reply.kind == 1 && offset == -1);
        offset = static_cast<int>(i);
      }
    }
    for (int row : repeated_predecessors) {
      int const offset = predecessor_reply(row);
      AMREX_ALWAYS_ASSERT(offset >= 0);
      auto const& reply = received_replies[offset];
      apply_reply({row, 1, reply.volume, reply.source_bits});
    }
  }
  for (auto const& [row, first] : pending_targets)
    replay_target(row, first);
  decltype(pending_targets)().swap(pending_targets);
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
  }
  // Construction is collective. Report the first bad row on every rank so
  // callers can catch the failure without leaving peers in a later MPI call.
  int const failing_rank = case_io::FirstFailure(!mismatch.empty());
  if (failing_rank < ranks)
    throw std::runtime_error(case_io::FailureMessage(failing_rank, mismatch));
  // A validated zero-volume row carries no population and must not be written.
  m_rows.erase(std::remove_if(m_rows.begin(), m_rows.end(),
                              [](ReflectedTargetRow const& row) {
                                return row.target_volume == 0.0;
                              }),
               m_rows.end());
}

} // namespace lbm3d::ibm
