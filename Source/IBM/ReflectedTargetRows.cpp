#include "ReflectedTargetRows.H"

#include "MpiOffsets.H"
#include "ReflectedTargetRoutes.H"
#include "SurfelGrid.H"

#include <D3Q19.H>
#include <SurfelData.H>

#include <AMReX.H>
#include <AMReX_BoxArray.H>
#include <AMReX_DistributionMapping.H>
#include <AMReX_Geometry.H>
#include <AMReX_ParallelDescriptor.H>

#include <mpi.h>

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
#include <type_traits>
#include <utility>

namespace lbm3d::ibm {
namespace {

using CellIndex = case_io::CellIndex;
using SourceKey = std::pair<CellIndex, int>;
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
  std::vector<int> offsets;
};

template <typename T>
ReceivedRecords<T>
ExchangeRecords(std::vector<std::vector<T>> const& outgoing) {
  static_assert(std::is_trivially_copyable_v<T>);
  int const ranks = amrex::ParallelDescriptor::NProcs();
  MPI_Comm const comm = amrex::ParallelDescriptor::Communicator();
  std::vector<int> send_offsets(ranks + 1);
  for (int rank = 0; rank < ranks; ++rank) {
    std::size_t const next =
        std::size_t(send_offsets[rank]) + outgoing[rank].size();
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
        next <= std::size_t(std::numeric_limits<int>::max() / sizeof(T)),
        "Reflected target row exchange exceeds MPI count range.");
    send_offsets[rank + 1] = static_cast<int>(next);
  }
  std::vector<int> send_counts(ranks);
  for (int rank = 0; rank < ranks; ++rank) {
    send_counts[rank] = send_offsets[rank + 1] - send_offsets[rank];
  }
  std::vector<int> receive_counts(ranks);
  BL_MPI_REQUIRE(MPI_Alltoall(send_counts.data(), 1, MPI_INT,
                              receive_counts.data(), 1, MPI_INT, comm));
  std::vector<int> receive_offsets(ranks + 1);
  for (int rank = 0; rank < ranks; ++rank) {
    std::size_t const next =
        std::size_t(receive_offsets[rank]) + receive_counts[rank];
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
        next <= std::size_t(std::numeric_limits<int>::max() / sizeof(T)),
        "Received reflected target rows exceed MPI count range.");
    receive_offsets[rank + 1] = static_cast<int>(next);
  }
  std::vector<T> send_values;
  send_values.reserve(send_offsets.back());
  for (auto const& part : outgoing) {
    send_values.insert(send_values.end(), part.begin(), part.end());
  }
  std::vector<T> receive_values(receive_offsets.back());
  int const record_bytes = sizeof(T);
  auto const send_bytes = detail::MpiCounts(send_offsets, record_bytes);
  auto const send_positions =
      detail::MpiDisplacements(send_offsets, record_bytes);
  auto const receive_bytes = detail::MpiCounts(receive_offsets, record_bytes);
  auto const receive_positions =
      detail::MpiDisplacements(receive_offsets, record_bytes);
  BL_MPI_REQUIRE(MPI_Alltoallv(send_values.data(), send_bytes.data(),
                               send_positions.data(), MPI_BYTE,
                               receive_values.data(), receive_bytes.data(),
                               receive_positions.data(), MPI_BYTE, comm));
  return {std::move(receive_values), std::move(receive_offsets)};
}

bool MakeSlot(RowKey const& key, amrex::Geometry const& geometry,
              bool old_step_even, SlotKey& slot) {
  slot.first = key.target;
  if (old_step_even &&
      !detail::ShiftCell(key.target, key.direction, -1, geometry, slot.first)) {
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

ReflectedTargetRows::ReflectedTargetRows(
    std::vector<case_io::TransportSourceData> const& local_sources,
    std::vector<SurfelBoxData> const& local_surfel_boxes,
    ReflectedTargetRoutes& target_routes, amrex::BoxArray const& boxes,
    amrex::DistributionMapping const& mapping, amrex::Geometry const& geometry,
    bool old_step_even, std::vector<case_io::CellIndex> const& receivers) {
  int const ranks = amrex::ParallelDescriptor::NProcs();
  int const my_rank = amrex::ParallelDescriptor::MyProc();
  double const cell_volume =
      geometry.CellSize(0) * geometry.CellSize(1) * geometry.CellSize(2);
  std::map<CellIndex, double> local_fluid_volumes;
  for (auto const& box : local_surfel_boxes) {
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
        box.box_id >= 0 && std::size_t(box.box_id) < boxes.size() &&
            mapping[box.box_id] == my_rank,
        "Reflected row fluid box must belong to this rank.");
    for (auto const& fluid : box.fluid_cells) {
      AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
          detail::OwnerOfCell(fluid.cell, boxes, mapping) == my_rank &&
              local_fluid_volumes.emplace(fluid.cell, fluid.volume).second,
          "Reflected fluid volume must have one valid-cell owner.");
    }
  }
  std::set<SourceKey> local_source_keys;
  std::set<RowKey> candidate_rows;
  for (auto const& source : local_sources) {
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
        detail::OwnerOfCell(source.source_cell, boxes, mapping) == my_rank,
        "Reflected source must belong to this rank.");
    int const q = source.incoming_direction;
    local_source_keys.emplace(source.source_cell, q);
    CellIndex successor{};
    if (detail::ShiftCell(source.source_cell, q, 1, geometry, successor)) {
      candidate_rows.insert({successor, q});
    }
  }
  for (auto const& [cell, volume] : local_fluid_volumes) {
    (void)volume;
    for (int q = 1; q < d3q19::ndir; ++q) {
      candidate_rows.insert({cell, q});
      CellIndex successor{};
      if (detail::ShiftCell(cell, q, 1, geometry, successor)) {
        candidate_rows.insert({successor, q});
      }
    }
  }
  // A force couple may touch an ordinary fluid neighbor. Include its
  // direct predecessors and rest population in the physical mass ledger.
  for (auto const& cell : receivers)
    for (int q = 0; q < d3q19::ndir; ++q)
      candidate_rows.insert({cell, q});
  auto const& explicit_routes = target_routes.TargetRoutes();
  for (auto const& route : explicit_routes) {
    candidate_rows.insert({route.target_cell, route.outgoing_direction});
  }

  std::vector<std::vector<RowKey>> row_messages(ranks);
  for (RowKey const& key : candidate_rows) {
    int const target_owner =
        detail::FindOwnerOfCell(key.target, boxes, mapping);
    if (target_owner < 0) {
      continue;
    }
    SlotKey slot;
    if (!MakeSlot(key, geometry, old_step_even, slot)) {
      continue;
    }
    int const owner = old_step_even
                          ? detail::FindOwnerOfCell(slot.first, boxes, mapping)
                          : target_owner;
    if (owner < 0) {
      auto const fluid = local_fluid_volumes.find(key.target);
      AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
          fluid != local_fluid_volumes.end() && fluid->second == 0.0,
          "Positive reflected target lacks a valid AA slot.");
      continue;
    }
    row_messages[owner].push_back(key);
  }
  ReceivedRecords<RowKey> const received_rows = ExchangeRecords(row_messages);
  std::map<SlotKey, RowKey> row_keys;
  for (RowKey const& key : received_rows.values) {
    SlotKey slot;
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
        MakeSlot(key, geometry, old_step_even, slot) &&
            detail::OwnerOfCell(slot.first, boxes, mapping) == my_rank,
        "Reflected target row reached the wrong AA slot owner.");
    auto const [entry, inserted] = row_keys.emplace(slot, key);
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
        inserted || (entry->second.target == key.target &&
                     entry->second.direction == key.direction),
        "Two reflected target rows address the same AA slot.");
  }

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

  auto const source_route_volumes =
      SourceRouteVolumes(local_sources, target_routes.SourceRoutes());
  // Route() reuses its per-step buffer, so consume these static volumes now.
  auto const& routed_volumes = target_routes.Route(source_route_volumes.data(),
                                                   source_route_volumes.size());
  for (auto& row : m_rows) {
    for (int index = row.first_route; index < row.end_route; ++index) {
      row.explicit_volume += routed_volumes[index];
    }
  }

  std::vector<std::vector<VolumeQuery>> queries(ranks);
  AMREX_ALWAYS_ASSERT(m_rows.size() <=
                      std::size_t(std::numeric_limits<int>::max()));
  std::vector<int> expected_replies(m_rows.size());
  std::vector<int> seen_replies(m_rows.size());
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
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
        (seen_replies[reply.row_index] & bit) == 0,
        "Duplicate reflected target volume reply.");
    seen_replies[reply.row_index] |= bit;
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
    expected_replies[query.row_index] |= 1 << query.kind;
    if (owner == my_rank)
      apply_reply(lookup_volume(query));
    else
      queries[owner].push_back(query);
  };
  for (std::size_t index = 0; index < m_rows.size(); ++index) {
    auto& row = m_rows[index];
    // MakeSlot already established local ownership of the successor
    // on odd steps and of its predecessor on even steps.
    int const target_owner =
        old_step_even ? detail::OwnerOfCell(row.target_cell, boxes, mapping)
                      : my_rank;
    request_volume(target_owner, {static_cast<int>(index), 0, row.target_cell,
                                  row.outgoing_direction});
    CellIndex predecessor{};
    if (detail::ShiftCell(row.target_cell, row.outgoing_direction, -1, geometry,
                          predecessor)) {
      int const source_owner =
          old_step_even ? my_rank
                        : detail::FindOwnerOfCell(predecessor, boxes, mapping);
      if (source_owner >= 0) {
        row.implicit_predecessor_cell = predecessor;
        request_volume(source_owner, {static_cast<int>(index), 1, predecessor,
                                      row.outgoing_direction});
      }
    }
  }
  ReceivedRecords<VolumeQuery> const received_queries =
      ExchangeRecords(queries);
  std::vector<std::vector<VolumeReply>> replies(ranks);
  for (int requester = 0; requester < ranks; ++requester) {
    for (int index = received_queries.offsets[requester];
         index < received_queries.offsets[requester + 1]; ++index) {
      VolumeQuery const& query = received_queries.values[index];
      replies[requester].push_back(lookup_volume(query));
    }
  }
  ReceivedRecords<VolumeReply> const received_replies =
      ExchangeRecords(replies);
  for (VolumeReply const& reply : received_replies.values) {
    apply_reply(reply);
  }
  std::string mismatch;
  for (std::size_t index = 0; index < m_rows.size(); ++index) {
    auto const& row = m_rows[index];
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
        seen_replies[index] == expected_replies[index],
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
  BL_MPI_REQUIRE(MPI_Allreduce(MPI_IN_PLACE, &failing_rank, 1, MPI_INT, MPI_MIN,
                               amrex::ParallelDescriptor::Communicator()));
  if (failing_rank < ranks) {
    int message_size = static_cast<int>(mismatch.size());
    BL_MPI_REQUIRE(MPI_Bcast(&message_size, 1, MPI_INT, failing_rank,
                             amrex::ParallelDescriptor::Communicator()));
    mismatch.resize(message_size);
    BL_MPI_REQUIRE(MPI_Bcast(mismatch.data(), message_size, MPI_CHAR,
                             failing_rank,
                             amrex::ParallelDescriptor::Communicator()));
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
