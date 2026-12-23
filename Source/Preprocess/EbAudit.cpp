#include "EbAudit.H"
#include "EbTransport.H"
#include "DistributedRecords.H"
#include "GridOwners.H"
#include <BlockCellLookup.H>
#include <GridQuery.H>

#include <AMReX_ParallelDescriptor.H>

#include <cstdint>
#include <exception>
#include <map>
#include <set>
#include <sstream>
#include <stdexcept>

namespace lbm3d::preprocess {
namespace {
using namespace amrex;
using namespace case_io;
struct Key {
  CellIndex cell;
  int direction;
  bool operator<(Key const& other) const {
    return std::tie(cell, direction) < std::tie(other.cell, other.direction);
  }
};
struct Arrival {
  Key key;
  TransportMoment moment;
  bool replaces_direct;
};
struct Row {
  TransportMoment total;
  int count = 0;
  bool explicit_predecessor = false;
  void Add(TransportMoment const& m) {
    total.volume += m.volume;
    for (int d = 0; d < 3; ++d)
      total.first_moment[d] += m.first_moment[d];
    ++count;
  }
};

CellIndex Move(CellIndex const& cell, int q) {
  return {cell[0] + d3q19::cx[q], cell[1] + d3q19::cy[q],
          cell[2] + d3q19::cz[q]};
}

} // namespace

void AuditEbTransport(BoxArray const& boxes, DistributionMapping const& mapping,
                      Geometry const& geometry,
                      std::span<SurfelBoxData const> fluid,
                      std::span<EbBlock const> plans, EbAuditRouting routing) {
  // Generated flights, face checks, gradients and target predecessors
  // reach at most one cell. A package readback has no such guarantee.
  std::vector<int> peers;
  if (routing == EbAuditRouting::GeneratedNeighbors)
    peers =
        EbNeighborRanks(boxes, mapping, plans, geometry, EbNeighborhood::Audit)
            .audit;
  AuditEbTransport(boxes, mapping, geometry, fluid, plans, std::move(peers));
}

void AuditEbTransport(BoxArray const& boxes, DistributionMapping const& mapping,
                      Geometry const& geometry,
                      std::span<SurfelBoxData const> fluid,
                      std::span<EbBlock const> plans, std::vector<int> peers) {
  RecordExchangeWorkspace exchange(std::move(peers));
  int const slots = exchange.Slots();
  int const rank = ParallelDescriptor::MyProc();
  double const dx = geometry.CellSize(0);
  double const volume = dx * dx * dx;
  Point3 const width{dx, dx, dx};
  TransportMoment const regular{
      volume, {volume * dx / 2, volume * dx / 2, volume * dx / 2}};
  grid::CellLookup lookup(boxes);
  auto owner = [&](auto& cells, CellIndex const& cell) {
    int const peer = cells.FindOwner(cell, mapping);
    if (peer < 0)
      throw std::invalid_argument("EB2 route outside finest valid cells.");
    return peer;
  };
  std::map<CellIndex, TransportMoment> moments;
  for (auto const& block : fluid) {
    for (auto const& record : block.fluid_cells) {
      auto const [position, inserted] = moments.try_emplace(record.cell);
      if (!inserted || !std::isfinite(record.volume) || record.volume < 0. ||
          record.volume >
              volume * (1 + 64 * std::numeric_limits<double>::epsilon()))
        throw std::invalid_argument("Duplicate or invalid EB2 fluid record.");
      auto& m = position->second;
      m.volume = record.volume;
      for (int d = 0; d < 3; ++d) {
        m.first_moment[d] =
            m.volume *
            (record.centroid[d] - (geometry.ProbLo(d) + record.cell[d] * dx));
      }
    }
  }
  auto moment = [&](CellIndex const& cell) {
    auto const iter = moments.find(cell);
    return iter == moments.end() ? regular : iter->second;
  };
  // A partial face is owned by the lower-index cell. Its upper neighbor
  // supplies a second observation, even if it belongs to a different rank.
  struct Face {
    Key key;
    double fraction;
    std::array<double, 2> center;
    int side;
  };
  std::map<Key, Face> pending;
  auto verify_face = [&](Face const& face) {
    auto const [position, inserted] = pending.emplace(face.key, face);
    if (inserted)
      return;
    auto const& other = position->second;
    if (other.side == face.side || other.fraction != face.fraction ||
        other.center != face.center)
      throw std::invalid_argument(
          "EB2 shared aperture or face centroid disagrees across cells.");
    pending.erase(position);
  };
  // Exchange clears each table. Reuse its outer capacity for faces,
  // arrivals and requests, with a second table for stencils then replies.
  RecordBuffers sends(slots), paired(slots);
  std::set<CellIndex> required;
  grid::BlockCellLookup cells(boxes);
  for (auto const& block : plans) {
    cells.Bind(block.box_id);
    for (auto const& boundary : block.boundaries) {
      auto const fluid_cell = moments.find(boundary.cell);
      if (fluid_cell == moments.end() || fluid_cell->second.volume <= 0.)
        throw std::invalid_argument(
            "EB2 boundary has no corresponding fluid record.");
      for (int f = 0; f < 6; ++f) {
        double const fraction = boundary.aperture[f];
        if (fraction == 0. || fraction == 1.)
          continue;
        auto lower = boundary.cell;
        if (f % 2 == 0)
          --lower[f / 2];
        Face const face{
            {lower, f / 2}, fraction, boundary.face_centroid[f], f % 2};
        int const peer = owner(cells, lower);
        if (peer == rank)
          verify_face(face);
        else
          AppendRecord(sends[exchange.Slot(peer)], face);
      }
    }
    for (auto const& gradient : block.gradients)
      for (auto const& neighbor : gradient.neighbors)
        required.insert(neighbor.cell);
  }
  auto require_fluid = [&](CellIndex const& cell) {
    if (moment(cell).volume <= 0.)
      throw std::invalid_argument("EB2 gradient samples a solid neighbor.");
  };
  // Route each unique stencil cell once, preserving the original priority
  // of shared-face diagnostics over local stencil errors.
  std::exception_ptr stencil_error;
  try {
    for (auto const& cell : required) {
      int const peer = owner(lookup, cell);
      if (peer == rank)
        require_fluid(cell);
      else
        AppendRecord(paired[exchange.Slot(peer)], cell);
    }
  } catch (std::invalid_argument const&) {
    stencil_error = std::current_exception();
  }
  required.clear();
  {
    auto [face_bytes, stencil_bytes] =
        exchange.PairedReceiveCounts(sends, paired);
    exchange.ExchangeAndVisit<Face>(
        std::move(sends), [&](auto const& face, int) { verify_face(face); },
        face_bytes);
    if (!pending.empty())
      throw std::invalid_argument("Missing neighbor on an EB2 partial face.");
    if (stencil_error)
      std::rethrow_exception(stencil_error);
    exchange.ExchangeAndVisit<CellIndex>(
        std::move(paired), [&](auto const& cell, int) { require_fluid(cell); },
        stencil_bytes);
  }
  sends.resize(slots);
  std::map<Key, Row> rows;
  auto deliver = [&](Arrival const& entry) {
    auto& row = rows[entry.key];
    if (entry.replaces_direct) {
      if (row.explicit_predecessor)
        throw std::invalid_argument("Duplicate EB2 source and direction.");
      row.explicit_predecessor = true;
    } else
      row.Add(entry.moment);
  };
  std::size_t cut_cells = 0, sources = 0, paths = 0;
  for (auto const& block : plans) {
    cells.Bind(block.box_id);
    auto send = [&](Arrival const& entry) {
      int const peer = owner(cells, entry.key.cell);
      if (peer == rank)
        deliver(entry);
      else
        AppendRecord(sends[exchange.Slot(peer)], entry);
    };
    cut_cells += block.boundaries.size();
    sources += block.sources.size();
    for (auto const& source : block.sources) {
      auto const stored = moment(source.source);
      if (!TargetRowVolumeCloses(stored.volume, source.fluid.volume, volume)) {
        throw std::invalid_argument("EB2 source and fluid data disagree.");
      }
      for (int d = 0; d < 3; ++d) {
        double const scale = std::abs(geometry.ProbLo(d)) +
                             dx * (1. + std::abs(source.source[d]));
        if (std::abs(stored.first_moment[d] - source.fluid.first_moment[d]) >
            64 * std::numeric_limits<double>::epsilon() * scale *
                source.fluid.volume)
          throw std::invalid_argument(
              "EB2 source and fluid centroids disagree.");
      }
      // Use local-coordinate moments for closure, avoiding cancellation in
      // the global centroid of a cell far from the domain origin.
      moments[source.source] = source.fluid;
      for (int q = 1; q < d3q19::ndir; ++q) {
        auto const& routes = source.directions[q].routes;
        if (routes.empty())
          continue;
        paths += routes.size();
        Row departure;
        send({{Move(source.source, q), q}, {}, true});
        rows.try_emplace(Key{source.source, d3q19::opposite[q]});
        for (auto const& route : routes) {
          departure.Add(route.departure);
          send(
              {{route.target, route.outgoing_direction}, route.arrival, false});
        }
        CheckEbRow(departure.total, source.fluid, width, departure.count);
      }
    }
  }
  exchange.ExchangeAndVisit<Arrival>(
      std::move(sends), [&](auto const& entry, int) { deliver(entry); });
  // A missing replacement marker means the untouched predecessor streams
  // its entire volume. A straight flight preserves the cell-local moment.
  sends.resize(slots);
  paired.resize(slots);
  for (auto& [key, row] : rows) {
    if (row.explicit_predecessor)
      continue;
    auto const previous = Move(key.cell, d3q19::opposite[key.direction]);
    int const peer = owner(lookup, previous);
    if (peer == rank)
      row.Add(moment(previous));
    else
      AppendRecord(sends[exchange.Slot(peer)], key);
  }
  auto const reply_bytes = OneToOneReplyBytes<Key, Arrival>(sends);
  exchange.ExchangeAndConsume(
      std::move(sends), [&](ReceivedByteChunks const& incoming) {
        incoming.ForEachWithSlot<Key>([&](Key const& key, std::size_t slot,
                                          std::size_t count) {
          auto& reply = paired[slot];
          if (reply.empty())
            ReserveRecords<Arrival>(reply, count);
          auto const previous = Move(key.cell, d3q19::opposite[key.direction]);
          AppendRecord(reply, Arrival{key, moment(previous), false});
        });
      });
  exchange.ExchangeAndVisit<Arrival>(
      std::move(paired), [&](auto const& entry, int) { deliver(entry); },
      reply_bytes);
  for (auto const& [key, row] : rows) {
    try {
      CheckEbRow(row.total, moment(key.cell), width, row.count);
    } catch (std::invalid_argument const& error) {
      std::ostringstream message;
      message << "EB2 target " << IntVect(key.cell) << " q=" << key.direction
              << " " << error.what();
      throw std::invalid_argument(message.str());
    }
  }
  Long const local_count = static_cast<Long>(rows.size());
  Long count = local_count;
  ParallelDescriptor::ReduceLongSum(count);
  if (count == 0)
    throw std::invalid_argument("EB2 surface not resolved on finest grid.");
  AllPrint() << "EB2 rank=" << rank << " target_rows=" << local_count
             << " blocks=" << plans.size() << " cuts=" << cut_cells
             << " sources=" << sources << " paths=" << paths << "\n";
}
} // namespace lbm3d::preprocess
