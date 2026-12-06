#include "ReflectedTransportAudit.H"

#include "DistributedRecords.H"

#include <D3Q19.H>

#include <AMReX.H>
#include <AMReX_ParallelDescriptor.H>
#include <AMReX_Print.H>

#include <mpi.h>

#include <cstddef>
#include <cstdint>
#include <sstream>
#include <unordered_map>
#include <unordered_set>
#include <utility>

namespace lbm3d::preprocess {
namespace {

using TargetKey = std::pair<CellIndex, int>;

struct CellHash {
  std::size_t operator()(CellIndex const& cell) const noexcept {
    std::uint64_t value = 1469598103934665603ull;
    for (int coordinate : cell) {
      value ^= static_cast<std::uint32_t>(coordinate);
      value *= 1099511628211ull;
    }
    return static_cast<std::size_t>(value);
  }
};

struct TargetHash {
  std::size_t operator()(TargetKey const& key) const noexcept {
    std::uint64_t value = CellHash{}(key.first);
    value ^= static_cast<std::uint32_t>(key.second);
    value *= 1099511628211ull;
    return static_cast<std::size_t>(value);
  }
};

struct TargetVolumeRecord {
  CellIndex target;
  int direction;
  double volume;
};

struct PredecessorQuery {
  CellIndex target;
  int direction;
};

struct PredecessorReply {
  double implicit_volume;
};

struct TargetRow {
  double explicit_volume = 0.0;
  double implicit_volume = 0.0;
  bool has_predecessor = false;
};

int FindBox(amrex::BoxArray const& boxes, CellIndex const& cell) {
  amrex::IntVect const index(AMREX_D_DECL(cell[0], cell[1], cell[2]));
  auto const intersections = boxes.intersections(amrex::Box(index, index));
  return intersections.size() == 1 ? intersections.front().first : -1;
}

CellIndex Predecessor(CellIndex const& target, int q) {
  return {target[0] - d3q19::cx[q], target[1] - d3q19::cy[q],
          target[2] - d3q19::cz[q]};
}

CellIndex Successor(CellIndex const& source, int q) {
  return {source[0] + d3q19::cx[q], source[1] + d3q19::cy[q],
          source[2] + d3q19::cz[q]};
}

} // namespace

void AppendReflectedAuditRecords(std::deque<ReflectedAuditRecord>& records,
                                 case_io::ReflectedTransportBoxData const& box,
                                 amrex::BoxArray const& boxes,
                                 amrex::DistributionMapping const& mapping) {
  AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
      box.box_id >= 0 && box.box_id < boxes.size() &&
          mapping[box.box_id] == amrex::ParallelDescriptor::MyProc(),
      "Reflected transport audit needs locally owned source boxes.");
  for (auto const& source : box.sources) {
    records.push_back({source.source_cell, source.incoming_direction, 0.0,
                       ReflectedAuditKind::Source});
    for (auto const& target : source.targets) {
      records.push_back({target.target_cell, target.outgoing_direction,
                         target.moment.volume, ReflectedAuditKind::Target});
    }
  }
}

void ValidateReflectedTransportRows(
    std::deque<ReflectedAuditRecord>&& records, amrex::BoxArray const& boxes,
    amrex::DistributionMapping const& mapping,
    FluidCellMoment const& fluid_moment,
    std::vector<CellIndex> const& affected_cells, double cell_volume) {
  int const ranks = amrex::ParallelDescriptor::NProcs();
  int const my_rank = amrex::ParallelDescriptor::MyProc();
  std::unordered_map<CellIndex, int, CellHash> box_cache;
  auto box_of = [&](CellIndex const& cell) {
    auto [entry, inserted] = box_cache.try_emplace(cell, -1);
    if (inserted) {
      entry->second = FindBox(boxes, cell);
    }
    return entry->second;
  };
  std::unordered_set<TargetKey, TargetHash> local_sources;
  std::unordered_map<TargetKey, TargetRow, TargetHash> rows;
  // Release target records before routing predecessor queries.
  {
    std::unordered_map<TargetKey, double, TargetHash> local_targets;
    for (ReflectedAuditRecord const& record : records) {
      if (record.kind == ReflectedAuditKind::Source) {
        local_sources.emplace(record.cell, record.direction);
        CellIndex const ordinary_target =
            Successor(record.cell, record.direction);
        if (box_of(ordinary_target) >= 0) {
          local_targets.try_emplace({ordinary_target, record.direction}, 0.0);
        }
      } else {
        local_targets[{record.cell, record.direction}] += record.volume;
      }
    }
    std::deque<ReflectedAuditRecord>().swap(records);

    std::vector<std::vector<char>> outgoing(ranks);
    for (auto const& [key, volume] : local_targets) {
      int const box_id = box_of(key.first);
      AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
          box_id >= 0, "Reflected transport target leaves finest-level boxes.");
      int const destination = mapping[box_id];
      if (destination != my_rank) {
        AppendRecord(outgoing[destination],
                     TargetVolumeRecord{key.first, key.second, volume});
      }
    }
    ReceivedByteChunks const target_messages =
        ExchangeByteChunks(std::move(outgoing));
    for (int sender = 0; sender < ranks; ++sender) {
      if (sender == my_rank) {
        for (auto const& [key, volume] : local_targets) {
          if (mapping[box_of(key.first)] == my_rank) {
            rows[key].explicit_volume += volume;
          }
        }
        continue;
      }
      std::size_t cursor = target_messages.offsets[sender];
      std::size_t const end = target_messages.offsets[sender + 1];
      while (cursor < end) {
        TargetVolumeRecord const record =
            ReadRecord<TargetVolumeRecord>(target_messages.bytes, cursor, end);
        rows[{record.target, record.direction}].explicit_volume +=
            record.volume;
      }
    }
  }
  {
    std::unordered_set<CellIndex, CellHash> zero_fluid_cells;
    zero_fluid_cells.reserve(affected_cells.size());
    for (CellIndex const& cell : affected_cells) {
      if (fluid_moment(cell).volume == 0.0) {
        zero_fluid_cells.insert(cell);
      }
    }
    for (CellIndex const& cell : affected_cells) {
      if (zero_fluid_cells.find(cell) != zero_fluid_cells.end()) {
        bool surrounded_by_solid = true;
        for (int q = 1; q < d3q19::ndir; ++q) {
          if (zero_fluid_cells.find(Successor(cell, q)) ==
              zero_fluid_cells.end()) {
            surrounded_by_solid = false;
            break;
          }
        }
        // A zero-fluid cell with only zero-fluid neighbors has no implicit
        // transport. Explicit targets already contributed to rows.
        if (surrounded_by_solid) {
          continue;
        }
      }
      int const box_id = box_of(cell);
      if (box_id < 0) {
        continue;
      }
      for (int q = 1; q < d3q19::ndir; ++q) {
        if (mapping[box_id] == my_rank) {
          rows.try_emplace({cell, q});
        }
        CellIndex const target = Successor(cell, q);
        int const target_box = box_of(target);
        if (target_box >= 0 && mapping[target_box] == my_rank) {
          rows.try_emplace({target, q});
        }
      }
    }
  }

  // Query and reply buffers do not overlap with the final row check.
  {
    std::vector<std::vector<TargetKey>> remote_queries(ranks);
    std::vector<std::vector<char>> reply_outgoing(ranks);
    {
      std::vector<std::vector<char>> query_outgoing(ranks);
      for (auto& [key, row] : rows) {
        CellIndex const source = Predecessor(key.first, key.second);
        int const box_id = box_of(source);
        if (box_id < 0) {
          row.has_predecessor = true;
          continue;
        }
        int const owner = mapping[box_id];
        if (owner == my_rank) {
          row.implicit_volume = local_sources.count({source, key.second}) == 0
                                    ? fluid_moment(source).volume
                                    : 0.0;
          row.has_predecessor = true;
        } else {
          remote_queries[owner].push_back(key);
          AppendRecord(query_outgoing[owner],
                       PredecessorQuery{key.first, key.second});
        }
      }
      ReceivedByteChunks const queries =
          ExchangeByteChunks(std::move(query_outgoing));
      for (int requester = 0; requester < ranks; ++requester) {
        if (requester == my_rank) {
          continue;
        }
        std::size_t cursor = queries.offsets[requester];
        std::size_t const end = queries.offsets[requester + 1];
        while (cursor < end) {
          PredecessorQuery const query =
              ReadRecord<PredecessorQuery>(queries.bytes, cursor, end);
          CellIndex const source = Predecessor(query.target, query.direction);
          int const box_id = box_of(source);
          AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
              box_id >= 0 && mapping[box_id] == my_rank,
              "Reflected transport predecessor query reached the wrong rank.");
          double const implicit =
              local_sources.count({source, query.direction}) == 0
                  ? fluid_moment(source).volume
                  : 0.0;
          AppendRecord(reply_outgoing[requester], PredecessorReply{implicit});
        }
      }
    }
    ReceivedByteChunks const replies =
        ExchangeByteChunks(std::move(reply_outgoing));
    for (int sender = 0; sender < ranks; ++sender) {
      std::size_t cursor = replies.offsets[sender];
      std::size_t const end = replies.offsets[sender + 1];
      for (TargetKey const& key : remote_queries[sender]) {
        PredecessorReply const reply =
            ReadRecord<PredecessorReply>(replies.bytes, cursor, end);
        TargetRow& row = rows.at(key);
        AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
            !row.has_predecessor,
            "Reflected transport target row has duplicate predecessor.");
        row.implicit_volume = reply.implicit_volume;
        row.has_predecessor = true;
      }
      AMREX_ALWAYS_ASSERT_WITH_MESSAGE(cursor == end,
                                       "Reflected transport predecessor reply "
                                       "count does not match queries.");
    }
  }

  long long local_failures = 0;
  for (auto const& [key, row] : rows) {
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
        row.has_predecessor,
        "Reflected transport target row lacks a predecessor reply.");
    double const target_volume = fluid_moment(key.first).volume;
    double const total = row.explicit_volume + row.implicit_volume;
    if (!case_io::TargetRowVolumeCloses(total, target_volume, cell_volume)) {
      if (local_failures == 0) {
        std::ostringstream message;
        message.precision(17);
        message << "Reflected transport row mismatch rank=" << my_rank
                << " target=" << key.first[0] << ',' << key.first[1] << ','
                << key.first[2] << " q=" << key.second
                << " explicit=" << row.explicit_volume
                << " implicit=" << row.implicit_volume
                << " expected=" << target_volume;
        amrex::AllPrint() << message.str() << '\n';
      }
      ++local_failures;
    }
  }
  long long global_failures = 0;
  BL_MPI_REQUIRE(MPI_Allreduce(&local_failures, &global_failures, 1,
                               MPI_LONG_LONG, MPI_SUM,
                               amrex::ParallelDescriptor::Communicator()));
  AMREX_ALWAYS_ASSERT_WITH_MESSAGE(global_failures == 0,
                                   "Reflected transport target rows fail "
                                   "static-equilibrium volume closure.");
}

} // namespace lbm3d::preprocess
