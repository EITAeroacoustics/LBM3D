#include "ReflectedTargetRows.H"

#include "MpiOffsets.H"
#include "ReflectedTargetRoutes.H"
#include <BlockCellLookup.H>
#include <GridQuery.H>
#include <LatticeShift.H>

#include <D3Q19.H>
#include <SurfelData.H>

#include <AMReX.H>
#include <AMReX_BoxArray.H>
#include <AMReX_DistributionMapping.H>
#include <AMReX_Geometry.H>
#include <AMReX_ParallelDescriptor.H>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <iomanip>
#include <limits>
#include <map>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <tuple>
#include <utility>

namespace lbm3d::ibm {
namespace {

using CellIndex = case_io::CellIndex;
using RouteKey = std::tuple<CellIndex, int, CellIndex, int>;
using SlotKey = std::pair<CellIndex, int>;

struct RowKey {
  CellIndex target;
  int direction;

  bool operator<(RowKey const& other) const noexcept {
    return std::tie(target, direction) <
           std::tie(other.target, other.direction);
  }
};

struct VolumeQuery {
  int row_index;
  int kind; // 0: target volume; 1: predecessor volume and source status.
  CellIndex cell;
  int direction;
};

struct VolumeReply {
  int row_index;
  int kind;
  double volume;
  int explicit_source;
};

template <typename T> struct ReceivedRecords {
  std::vector<T> values;
  std::vector<int> send_offsets, receive_offsets;
};

template <typename T>
ReceivedRecords<T> ExchangeRecords(detail::RankedRecords<T> outgoing) {
  std::vector<T> send_values;
  auto send_offsets =
      detail::GroupByRank(std::move(outgoing), send_values, sizeof(T));
  auto receive_offsets = detail::ReceiveOffsets(
      send_offsets, sizeof(T),
      "Received reflected target rows exceed MPI count range.");
  return {detail::ExchangePayload(send_values, send_offsets, receive_offsets),
          std::move(send_offsets), std::move(receive_offsets)};
}

bool MakeSlot(RowKey const& key, amrex::Geometry const& geometry,
              bool old_step_even, SlotKey& slot) {
  slot.first = key.target;
  if (old_step_even &&
      !ShiftCell(key.target, key.direction, -1, geometry, slot.first)) {
    return false;
  }
  slot.second = old_step_even ? d3q19::opposite[key.direction] : key.direction;
  return true;
}

std::vector<double> SourceRouteVolumes(
    std::vector<case_io::TransportSourceData> const& local_sources,
    std::vector<ReflectedTargetRoute> const& source_routes) {
  std::map<RouteKey, double> by_key;
  for (auto const& source : local_sources) {
    for (auto const& target : source.targets) {
      RouteKey const key{source.source_cell, source.incoming_direction,
                         target.target_cell, target.outgoing_direction};
      by_key[key] += target.moment.volume;
    }
  }
  AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
      by_key.size() == source_routes.size(),
      "Reflected source routes and target row volumes differ.");
  std::vector<double> volumes;
  volumes.reserve(source_routes.size());
  for (auto const& route : source_routes) {
    RouteKey const key{route.source_cell, route.incoming_direction,
                       route.target_cell, route.outgoing_direction};
    auto const found = by_key.find(key);
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
        found != by_key.end(),
        "Reflected target route lacks its source volume.");
    volumes.push_back(found->second);
  }
  return volumes;
}

} // namespace

ReflectedRowInputs::ReflectedRowInputs(
    std::vector<case_io::TransportSourceData> const& local_sources,
    std::vector<SurfelBoxData> const& local_surfel_boxes,
    ReflectedTargetRoutes const& routes, amrex::BoxArray const& boxes,
    amrex::DistributionMapping const& mapping) {
  int const my_rank = amrex::ParallelDescriptor::MyProc();
  grid::BlockCellLookup fluid_lookup(boxes);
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
  grid::CellLookup lookup(boxes);
  for (auto const& source : local_sources) {
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
        lookup.Owner(source.source_cell, mapping) == my_rank,
        "Reflected source must belong to this rank.");
    local_source_keys.emplace(source.source_cell, source.incoming_direction);
  }
  source_route_volumes =
      SourceRouteVolumes(local_sources, routes.SourceRoutes());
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
    amrex::Geometry const& geometry, bool old_step_even) {
  auto const& local_fluid_volumes = inputs.local_fluid_volumes;
  auto const& local_source_keys = inputs.local_source_keys;
  auto const& source_route_volumes = inputs.source_route_volumes;
  int const ranks = amrex::ParallelDescriptor::NProcs();
  int const my_rank = amrex::ParallelDescriptor::MyProc();
  double const cell_volume =
      geometry.CellSize(0) * geometry.CellSize(1) * geometry.CellSize(2);
  grid::CellLookup lookup(boxes);
  std::set<RowKey> candidate_rows;
  for (auto const& [cell, q] : local_source_keys) {
    CellIndex successor{};
    if (ShiftCell(cell, q, 1, geometry, successor)) {
      candidate_rows.insert({successor, q});
    }
  }
  for (auto const& [cell, volume] : local_fluid_volumes) {
    (void)volume;
    for (int q = 1; q < d3q19::ndir; ++q) {
      candidate_rows.insert({cell, q});
      CellIndex successor{};
      if (ShiftCell(cell, q, 1, geometry, successor)) {
        candidate_rows.insert({successor, q});
      }
    }
  }
  auto const& explicit_routes = target_routes.TargetRoutes();
  for (auto const& route : explicit_routes) {
    candidate_rows.insert({route.target_cell, route.outgoing_direction});
  }

  detail::RankedRecords<RowKey> row_messages;
  for (RowKey const& key : candidate_rows) {
    int const target_owner = lookup.FindOwner(key.target, mapping);
    if (target_owner < 0) {
      continue;
    }
    SlotKey slot;
    if (!MakeSlot(key, geometry, old_step_even, slot)) {
      continue;
    }
    int const owner =
        old_step_even ? lookup.FindOwner(slot.first, mapping) : target_owner;
    if (owner < 0) {
      auto const fluid = local_fluid_volumes.find(key.target);
      AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
          fluid != local_fluid_volumes.end() && fluid->second == 0.0,
          "Positive reflected target lacks a valid AA slot.");
      continue;
    }
    row_messages.emplace_back(owner, key);
  }
  candidate_rows.clear();
  using SlotRow = std::pair<SlotKey, RowKey>;
  std::vector<SlotRow> row_keys;
  {
    auto const received_rows = ExchangeRecords(std::move(row_messages)).values;
    row_keys.reserve(received_rows.size());
    for (RowKey const& key : received_rows) {
      SlotKey slot;
      AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
          MakeSlot(key, geometry, old_step_even, slot) &&
              lookup.Owner(slot.first, mapping) == my_rank,
          "Reflected target row reached the wrong AA slot owner.");
      row_keys.emplace_back(slot, key);
    }
  }
  // The target and its predecessor can propose the same row from different
  // ranks. Merge only identical rows, in the slot order used by the routes.
  std::sort(row_keys.begin(), row_keys.end(),
            [](SlotRow const& left, SlotRow const& right) {
              return left.first < right.first;
            });
  auto const same_slot = [](SlotRow const& left, SlotRow const& right) {
    if (left.first != right.first)
      return false;
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
        left.second.target == right.second.target &&
            left.second.direction == right.second.direction,
        "Two reflected target rows address the same AA slot.");
    return true;
  };
  row_keys.erase(std::unique(row_keys.begin(), row_keys.end(), same_slot),
                 row_keys.end());

  std::size_t route_index = 0;
  m_rows.reserve(row_keys.size());
  for (auto const& [slot, key] : row_keys) {
    ReflectedTargetRow row;
    row.target_cell = key.target;
    row.outgoing_direction = key.direction;
    row.slot_cell = slot.first;
    row.slot_component = slot.second;
    row.first_route = static_cast<int>(route_index);
    while (route_index < explicit_routes.size() &&
           explicit_routes[route_index].slot_cell == row.slot_cell &&
           explicit_routes[route_index].slot_component == row.slot_component) {
      AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
          explicit_routes[route_index].target_cell == row.target_cell &&
              explicit_routes[route_index].outgoing_direction ==
                  row.outgoing_direction,
          "Reflected target route has the wrong physical row.");
      ++route_index;
    }
    row.end_route = static_cast<int>(route_index);
    m_rows.push_back(row);
  }
  AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
      route_index == explicit_routes.size(),
      "Reflected target route lacks a target row.");
  decltype(row_keys)().swap(row_keys);

  // Route() reuses its per-step buffer, so consume these static volumes now.
  auto const& routed_volumes = target_routes.Route(source_route_volumes.data(),
                                                   source_route_volumes.size());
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
  auto const lookup_volume = [&](VolumeQuery const& query) {
    auto const found = local_fluid_volumes.find(query.cell);
    double const volume =
        found == local_fluid_volumes.end() ? cell_volume : found->second;
    int const explicit_source =
        query.kind == 1 &&
        local_source_keys.count({query.cell, query.direction}) != 0;
    return VolumeReply{query.row_index, query.kind, volume, explicit_source};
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
    } else if (!reply.explicit_source && reply.volume > 0.0) {
      row.has_implicit_predecessor = true;
      row.implicit_volume = reply.volume;
    }
  };
  // Resolve rank-local volume queries immediately. Remote and local rows
  // share the exact same reply validation and closure audit.
  auto const request_volume = [&](int owner, VolumeQuery const& query) {
    masks[query.row_index].expected |= 1 << query.kind;
    if (owner == my_rank)
      apply_reply(lookup_volume(query));
    else
      queries.emplace_back(owner, query);
  };
  for (std::size_t index = 0; index < m_rows.size(); ++index) {
    auto& row = m_rows[index];
    // MakeSlot already established local ownership of the successor
    // on odd steps and of its predecessor on even steps.
    int const target_owner =
        old_step_even ? lookup.Owner(row.target_cell, mapping) : my_rank;
    request_volume(target_owner, {static_cast<int>(index), 0, row.target_cell,
                                  row.outgoing_direction});
    CellIndex predecessor{};
    if (ShiftCell(row.target_cell, row.outgoing_direction, -1, geometry,
                  predecessor)) {
      int const source_owner =
          old_step_even ? my_rank : lookup.FindOwner(predecessor, mapping);
      if (source_owner >= 0) {
        row.implicit_predecessor_cell = predecessor;
        request_volume(source_owner, {static_cast<int>(index), 1, predecessor,
                                      row.outgoing_direction});
      }
    }
  }
  auto const received_queries = ExchangeRecords(std::move(queries));
  // One reply per query in sender order. Reverse the record offsets even on
  // idle ranks and scale them by the reply width inside ExchangePayload.
  std::vector<VolumeReply> replies;
  replies.reserve(received_queries.values.size());
  for (auto const& query : received_queries.values)
    replies.push_back(lookup_volume(query));
  auto const received_replies = detail::ExchangePayload(
      replies, received_queries.receive_offsets, received_queries.send_offsets);
  for (auto const& reply : received_replies) {
    apply_reply(reply);
  }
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
  int failing_rank = mismatch.empty() ? ranks : my_rank;
  namespace pd = amrex::ParallelDescriptor;
  pd::ReduceIntMin(failing_rank);
  if (failing_rank < ranks) {
    int message_size = static_cast<int>(mismatch.size());
    pd::Bcast(&message_size, 1, failing_rank);
    mismatch.resize(message_size);
    pd::Bcast(mismatch.data(), message_size, failing_rank);
    throw std::runtime_error(mismatch);
  }
  // A validated zero-volume row carries no population and must not be written.
  m_rows.erase(std::remove_if(m_rows.begin(), m_rows.end(),
                              [](ReflectedTargetRow const& row) {
                                return row.target_volume == 0.0;
                              }),
               m_rows.end());
}

} // namespace lbm3d::ibm
