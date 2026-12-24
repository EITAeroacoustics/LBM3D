#include <BlockCellLookup.H>
#include <GridQuery.H>
#include "EbSamplePlan.H"
#include "DistributedRecords.H"
#include "GridOwners.H"
#include <LatticeShift.H>
#include <AMReX_ParallelDescriptor.H>
#include <algorithm>
#include <cstdint>
#include <map>
#include <sstream>
#include <stdexcept>

namespace lbm3d::preprocess {
using case_io::CellIndex;
namespace pd = amrex::ParallelDescriptor;

namespace {
ReceivedByteChunks GatherPins(RecordBuffer&& payload) {
  int const root = pd::IOProcessorNumber();
  int const rank = pd::MyProc();
  // The root uses rank order. Leaves only need the root and their own slot.
  std::vector<int> peers;
  if (rank != root)
    peers = {std::min(rank, root), std::max(rank, root)};
  RecordExchangeWorkspace exchange(std::move(peers));

  // All ranks supply known counts so only the chunked payload needs a tag.
  // Leaves receive nothing, including from themselves.
  RecordCounts incoming(exchange.Slots());
  if (rank != root)
    std::fill(incoming.begin(), incoming.end(), 0);
  std::uint64_t bytes = payload.size();
  pd::Gather(&bytes, 1, incoming.data(), 1, root);
  RecordBuffers outgoing(exchange.Slots());
  outgoing[exchange.Slot(root)] = std::move(payload);
  return exchange.Exchange(std::move(outgoing), incoming);
}
} // namespace

std::string BuildEbSamplePlan(amrex::BoxArray const& boxes,
                              amrex::DistributionMapping const& mapping,
                              amrex::Geometry const& geometry,
                              std::span<SurfelBoxData const> fluid,
                              std::span<case_io::EbBlock const> plans,
                              std::vector<int> peers) {
  struct Request {
    CellIndex cell;
    int box, gradient, implicit;
  };
  grid::CellLookup lookup(boxes);
  // Route only box-boundary requests to the CPU owner of the sampled cell.
  // The owner's explicit-source and solid masks decide implicit eligibility.
  using Masks = std::array<int, 2>;
  using Key = std::pair<CellIndex, int>;
  std::map<Key, Masks> requests;
  std::map<CellIndex, int> excluded;
  auto request_implicit = [&](CellIndex const& cell, int receiver, int q) {
    requests[{cell, receiver}][1] |= 1 << q;
  };
  auto predecessor = [&](CellIndex const& target, int q, int receiver) {
    CellIndex cell;
    if (!ShiftCell(target, q, -1, geometry, cell))
      return;
    if (receiver >= 0 && !boxes[receiver].contains(amrex::IntVect(cell)))
      request_implicit(cell, receiver, q);
  };
  for (auto const& block : fluid) {
    auto const home = boxes[block.box_id];
    // Neither a direct neighbor nor its predecessor crosses the home
    // box from this interior. Solid cells still mask implicit streaming.
    auto const interior = amrex::grow(home, -eb_transport_reach);
    for (auto const& f : block.fluid_cells) {
      if (f.volume <= 0.)
        excluded[f.cell] = ~0;
      if (interior.contains(amrex::IntVect(f.cell)))
        continue;
      for (int q = 1; q < d3q19::ndir; ++q) {
        CellIndex neighbor;
        if (!ShiftCell(f.cell, q, 1, geometry, neighbor) ||
            home.contains(amrex::IntVect(neighbor)))
          continue;
        // One wrapped neighbor defines both directions across a box boundary.
        // The donor lookup below will discard requests into layout holes.
        request_implicit(neighbor, block.box_id, d3q19::opposite[q]);
        if (f.volume > 0.) {
          int const receiver = lookup.Find(neighbor);
          if (receiver >= 0)
            request_implicit(f.cell, receiver, q);
        }
      }
    }
  }
  grid::BlockCellLookup cells(boxes);
  for (auto const& block : plans) {
    cells.Bind(block.box_id);
    for (auto const& source : block.sources)
      for (int q = 1; q < d3q19::ndir; ++q) {
        auto const& routes = source.directions[q].routes;
        if (routes.empty())
          continue;
        excluded[source.source] |= 1 << q;
        for (auto const& route : routes)
          predecessor(route.target, route.outgoing_direction,
                      cells.Find(route.target));
      }
    for (auto const& gradient : block.gradients) {
      int const mask = excluded.at(gradient.source_cell);
      for (auto const& n : gradient.neighbors)
        if (!boxes[block.box_id].contains(amrex::IntVect(n.cell)))
          requests[{n.cell, block.box_id}][0] |= mask;
    }
  }
  {
    if (peers.empty() && pd::NProcs() > 1)
      peers = EbNeighborRanks(boxes, mapping, plans, geometry,
                              EbNeighborhood::Sample)
                  .sample;
    RecordExchangeWorkspace exchange(std::move(peers));
    RecordBuffers send(exchange.Slots());
    int const rank = pd::MyProc();
    // Keep local masks in place. Remote masks for the same key merge by OR.
    // Copy the cell before erasing any of its consumers.
    for (auto it = requests.begin(); it != requests.end();) {
      auto const cell = it->first.first;
      int const peer = lookup.FindOwner(cell, mapping);
      if (peer == rank) {
        while (it != requests.end() && it->first.first == cell)
          ++it;
        continue;
      }
      // Only implicit predecessors can fall in a sparse layout hole.
      int const slot = peer < 0 ? -1 : exchange.Slot(peer);
      do {
        auto const& [key, m] = *it;
        if (slot >= 0)
          AppendRecord(send[slot], Request{cell, key.second, m[0], m[1]});
        else
          AMREX_ALWAYS_ASSERT(m[0] == 0);
        it = requests.erase(it);
      } while (it != requests.end() && it->first.first == cell);
    }
    auto merge = [&](Request const& r, int) {
      auto& m = requests[{r.cell, r.box}];
      m[0] |= r.gradient;
      m[1] |= r.implicit;
    };
    exchange.ExchangeAndVisit<Request>(std::move(send), merge);
  }

  // For one (cell,q), sends = distinct ranks in {donor, consumers} minus
  // one. Store identical incidence sets once, with separate phase counts.
  using Groups = std::map<std::vector<int>, std::array<amrex::Long, 2>>;
  Groups groups;
  using PinRecord = std::array<amrex::Long, 3>;
  std::size_t pin_count = 0;
  std::vector<int> pins;
  for (auto it = requests.begin(); it != requests.end();) {
    auto first = it;
    auto cell = first->first.first;
    while (it != requests.end() && it->first.first == cell)
      ++it;
    auto mask = excluded.find(cell);
    int const available = mask == excluded.end() ? ~0 : ~mask->second;
    int const donor = lookup.Find(cell);
    for (int phase = 0; phase < 2; ++phase)
      for (int q = 1; q < d3q19::ndir; ++q) {
        pins.clear();
        for (auto j = first; j != it; ++j) {
          auto const& m = j->second;
          if ((m[0] | (phase ? m[1] & available : 0)) & (1 << q))
            pins.push_back(j->first.second);
        }
        if (!pins.empty()) {
          pins.insert(std::lower_bound(pins.begin(), pins.end(), donor), donor);
          auto [group, inserted] = groups.try_emplace(pins);
          if (inserted) {
            if (pins.size() > MaxRecordBytes / sizeof(PinRecord) - pin_count)
              throw std::length_error("EB sample plan exceeds host capacity.");
            pin_count += pins.size();
          }
          ++group->second[phase];
        }
      }
  }
  // Groups now own all pin IDs and phase counts. Drop the per-cell maps
  // before allocating the packed records and the I/O rank's receive buffer.
  requests.clear();
  excluded.clear();
  RecordBuffer payload;
  // The I/O rank merges remote counts into its local groups. Its zero-byte
  // contribution keeps every rank in the same gather and exchange.
  if (!pd::IOProcessor()) {
    ReserveRecords<PinRecord>(payload, pin_count);
    for (auto const& [ids, counts] : groups)
      for (int id : ids)
        AppendRecord(payload, PinRecord{id, id == ids.back() ? counts[0] : 0,
                                        id == ids.back() ? counts[1] : 0});
    groups.clear();
  }
  pins.clear();
  GatherPins(std::move(payload)).ForEach<PinRecord>([&](auto const& r, int) {
    pins.push_back(int(r[0]));
    if (r[1] || r[2]) {
      auto& count = groups[pins];
      count[0] += r[1];
      count[1] += r[2];
      pins.clear();
    }
  });
  AMREX_ALWAYS_ASSERT(pins.empty());
  std::ostringstream out;
  for (auto const& [ids, counts] : groups) {
    out << counts[0] << ' ' << counts[1];
    for (int id : ids)
      out << ' ' << id;
    out << '\n';
  }
  return out.str();
}
} // namespace lbm3d::preprocess
