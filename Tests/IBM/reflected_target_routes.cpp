#include "TestMesh.H"
#include "ValidBoxPack.H"

#include <CaseData.H>
#include <InitialStateWriter.H>
#include <LBM3D.H>
#include <MpiOffsets.H>
#include <PostCollisionCellSampler.H>
#include <ReflectedTargetRows.H>
#include <ReflectedTargetRoutes.H>
#include <ReflectedTargetWriter.H>
#include <ReflectedSampleIndex.H>
#include <LatticeShift.H>
#include <SurfelData.H>

#include <D3Q19.H>

#include <AMReX.H>
#include <AMReX_BoxIterator.H>
#include <AMReX_MFIter.H>
#include <AMReX_GpuLaunch.H>
#include <AMReX_ParallelDescriptor.H>

#include <mpi.h>

#include <algorithm>
#include <array>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace {

lbm3d::CaseDefinition InitialCase() {
  lbm3d::CaseDefinition definition;
  definition.initial_condition = [](lbm3d::InitialStateWriter& writer) {
    writer.Fill([] AMREX_GPU_DEVICE(int, int, int) noexcept {
      return lbm3d::MacroscopicState{1.0, 0.0, 0.0, 0.0};
    });
  };
  return definition;
}

// Exchange descriptor counts only. Rank zero and the owner contribute to
// the same prefix. Any additional ranks have neither sends nor receives.
void CheckRecordLimits() {
  namespace pd = amrex::ParallelDescriptor;
  namespace ibm = lbm3d::ibm::detail;
  constexpr int last = std::numeric_limits<int>::max();
  constexpr int width = sizeof(lbm3d::ibm::ReflectedTargetRoute);
  constexpr int old = last / width;
  int const owner = 1 % pd::NProcs();
  for (int n : {0, old - 1, old, old + 1, last - 1, last}) {
    std::vector<int> send(pd::NProcs() + 1);
    int const mine = (pd::MyProc() == 0 ? n / 2 : 0) +
                     (pd::MyProc() == owner ? n - n / 2 : 0);
    std::fill(send.begin() + owner + 1, send.end(), mine);
    auto const from = ibm::ReceiveOffsets(send, "Route count overflow.");
    AMREX_ALWAYS_ASSERT(from.back() == (pd::MyProc() == owner ? n : 0));
    std::size_t const bytes = std::size_t(from.back()) * width;
    std::size_t next = 0;
    lbm3d::PeerChunks<char>{bytes}.ForEach([&](std::size_t offset, int count) {
      AMREX_ALWAYS_ASSERT(offset == next && count > 0);
      next += count;
    });
    AMREX_ALWAYS_ASSERT(next == bytes);
  }
  for (int fields : {1, 3, 19}) {
    int const limit = last / fields;
    AMREX_ALWAYS_ASSERT(lbm3d::peer_layout::Fits(limit - 1, 1, fields) &&
                        !lbm3d::peer_layout::Fits(limit, 1, fields));
  }
}

void CheckAppendPayload() {
  namespace pd = amrex::ParallelDescriptor;
  namespace ibm = lbm3d::ibm::detail;
  using Row = std::array<int, 2>;
  int const peer = 1 % pd::NProcs();
  auto exchange = [](ibm::RankedRecords<Row> records, std::vector<Row>& rows) {
    std::vector<Row> send;
    auto const to = ibm::GroupByRank(std::move(records), send);
    auto const from = ibm::ReceiveOffsets(to, "Row overflow.");
    ibm::AppendPayload(send, to, from, rows);
  };

  std::vector<Row> rows;
  exchange({}, rows);
  AMREX_ALWAYS_ASSERT(rows.empty());
  // Fill the local prefix to force reallocation on the receiving rank.
  Row const local{pd::MyProc(), -1};
  rows.push_back(local);
  rows.resize(rows.capacity(), local);
  auto expected = rows;
  ibm::RankedRecords<Row> records;
  for (Row const row : {Row{0, 1}, Row{0, 2}}) {
    if (pd::MyProc() == 0)
      records.emplace_back(peer, row);
    if (pd::MyProc() == peer)
      expected.push_back(row);
  }
  exchange(std::move(records), rows);
  AMREX_ALWAYS_ASSERT(rows == expected);
}

void CheckShiftAtIndexLimits() {
  std::array<amrex::Real, 3> const physical_lo{0.0, 0.0, 0.0};
  std::array<amrex::Real, 3> const physical_hi{4.0, 4.0, 4.0};
  amrex::RealBox const bounds(physical_lo, physical_hi);
  amrex::Array<int, 3> const periodic{1, 0, 0};
  for (int const lo_x :
       {std::numeric_limits<int>::min(), std::numeric_limits<int>::max() - 4}) {
    int const hi_x = lo_x + 3;
    amrex::Box const domain(amrex::IntVect(lo_x, 0, 0),
                            amrex::IntVect(hi_x, 3, 3));
    amrex::Geometry const geometry(domain, bounds, 0, periodic);
    std::array<int, 3> neighbor{};
    AMREX_ALWAYS_ASSERT(
        lbm3d::ShiftCell({hi_x, 1, 1}, 1, 1, geometry, neighbor));
    AMREX_ALWAYS_ASSERT((neighbor == std::array<int, 3>{lo_x, 1, 1}));
    AMREX_ALWAYS_ASSERT(
        lbm3d::ShiftCell({lo_x, 1, 1}, 1, -1, geometry, neighbor));
    AMREX_ALWAYS_ASSERT((neighbor == std::array<int, 3>{hi_x, 1, 1}));
  }
}

void CheckRoutes(TestMesh const& mesh, bool old_step_even) {
  lbm3d::LBM3D solver(0.06, {}, InitialCase(), mesh.geometry, mesh.layout);
  solver.InitData();
  auto const& state = solver.DistributionState();
  int const ranks = amrex::ParallelDescriptor::NProcs();
  int const rank = amrex::ParallelDescriptor::MyProc();
  MPI_Comm const comm = amrex::ParallelDescriptor::Communicator();

  std::array<int, 3> local_cell{-1, -1, -1};
  for (amrex::MFIter mfi(state, false); mfi.isValid(); ++mfi) {
    auto const& box = mfi.validbox();
    local_cell = {box.smallEnd(0), box.smallEnd(1), box.smallEnd(2)};
    break;
  }
  AMREX_ALWAYS_ASSERT(local_cell[0] >= 0);
  std::vector<int> all_cells(3 * ranks);
  BL_MPI_REQUIRE(MPI_Allgather(local_cell.data(), 3, MPI_INT, all_cells.data(),
                               3, MPI_INT, comm));
  int const next_rank = (rank + 1) % ranks;
  lbm3d::case_io::CellIndex const target{all_cells[3 * next_rank],
                                         all_cells[3 * next_rank + 1],
                                         all_cells[3 * next_rank + 2]};
  lbm3d::case_io::CellIndex const local_target{
      local_cell[0] + 2, local_cell[1] + 1, local_cell[2]};
  lbm3d::case_io::TransportSourceData source_a;
  source_a.source_cell = local_cell;
  source_a.incoming_direction = 1;
  source_a.targets = {{local_target, 2, {0.5, {0.25, 0.25, 0.25}}},
                      {target, 1, {0.25, {0.125, 0.125, 0.125}}},
                      {target, 1, {0.25, {0.125, 0.125, 0.125}}}};
  lbm3d::case_io::TransportSourceData source_b;
  source_b.source_cell = {local_cell[0] + 1, local_cell[1], local_cell[2]};
  source_b.incoming_direction = 3;
  source_b.targets = {{target, 3, {0.5, {0.25, 0.25, 0.25}}},
                      {local_target, 4, {0.5, {0.25, 0.25, 0.25}}}};
  lbm3d::ibm::ReflectedTargetRoutes routes(
      {source_b, source_a}, state.boxArray(), state.DistributionMap(),
      mesh.geometry, old_step_even);
  AMREX_ALWAYS_ASSERT(routes.SourceRoutes().size() == 4);
  std::vector<double> masses;
  for (std::size_t index = 0; index < routes.SourceRoutes().size(); ++index) {
    masses.push_back(1000.0 + 100.0 * rank + index);
  }
  auto const received = routes.Route(masses.data(), masses.size());
  AMREX_ALWAYS_ASSERT(received.size() == routes.TargetRoutes().size());
  int local_count = 0;
  std::size_t sent = masses.size();
  for (std::size_t index = 0; index < received.size(); ++index) {
    auto const& address = routes.TargetRoutes()[index];
    AMREX_ALWAYS_ASSERT(received[index] == 1000.0 +
                                               100.0 * address.source_rank +
                                               address.source_route_index);
    lbm3d::case_io::CellIndex expected_slot = address.target_cell;
    if (old_step_even) {
      AMREX_ALWAYS_ASSERT(lbm3d::ShiftCell(address.target_cell,
                                           address.outgoing_direction, -1,
                                           mesh.geometry, expected_slot));
    }
    AMREX_ALWAYS_ASSERT(address.slot_cell == expected_slot);
    AMREX_ALWAYS_ASSERT(
        address.slot_component ==
        (old_step_even ? lbm3d::d3q19::opposite[address.outgoing_direction]
                       : address.outgoing_direction));
    amrex::IntVect const iv(address.slot_cell);
    auto const hits = state.boxArray().intersections(amrex::Box(iv, iv));
    AMREX_ALWAYS_ASSERT(hits.size() == 1 &&
                        state.DistributionMap()[hits.front().first] == rank);
    if (address.source_rank == rank)
      --sent;
    ++local_count;
  }
  int global_count = local_count;
  BL_MPI_REQUIRE(
      MPI_Allreduce(MPI_IN_PLACE, &global_count, 1, MPI_INT, MPI_SUM, comm));
  AMREX_ALWAYS_ASSERT(global_count == 4 * ranks);
  std::vector<double> const expected(received.begin(), received.end());
  lbm3d::ibm::detail::ReflectedStorage with_records, without_records;
  routes.AddStorage(with_records);
  routes.ReleaseRouteRecords();
  routes.AddStorage(without_records);
  // Local targets share their source records. Only MPI arrivals add records.
  std::size_t const local = masses.size() - sent;
  std::size_t const arrivals = received.size() - local;
  std::size_t const record_bytes =
      (masses.size() + arrivals) * sizeof(lbm3d::ibm::ReflectedTargetRoute) +
      received.size() * sizeof(double);
  AMREX_ALWAYS_ASSERT(with_records.host ==
                          without_records.host + record_bytes &&
                      with_records.device == without_records.device &&
                      with_records.pinned == without_records.pinned);
  AMREX_ALWAYS_ASSERT(routes.SourceRoutes().empty() &&
                      routes.TargetRoutes().empty());
  AMREX_ALWAYS_ASSERT(routes.Route(masses.data(), masses.size()) == expected);

  // Rank 0 sends to rank 1 only. Idle ranks must consume the same tag
  // before the next exchange involving every rank.
  if (ranks > 1) {
    std::vector<lbm3d::case_io::TransportSourceData> senders;
    if (rank == 0) {
      auto interior = target;
      ++interior[0];
      source_a.targets = {{interior, 1, {1., {0., 0., 0.}}}};
      senders.push_back(source_a);
    }
    lbm3d::ibm::ReflectedTargetRoutes one_way(senders, state.boxArray(),
                                              state.DistributionMap(),
                                              mesh.geometry, old_step_even);
    one_way.ReleaseRouteRecords();
    for (double mass : {0.25, 0.75}) {
      auto const& result = one_way.Route(&mass, senders.size());
      AMREX_ALWAYS_ASSERT(result.size() == (rank == 1 ? 1u : 0u));
      if (rank == 1)
        AMREX_ALWAYS_ASSERT(result.front() == mass);
    }
    AMREX_ALWAYS_ASSERT(routes.Route(masses.data(), masses.size()) == expected);
  }

  lbm3d::ibm::detail::ReflectedStorage before, after;
  routes.AddStorage(before);
  routes.ReleaseHostTargets();
  routes.AddStorage(after);
  std::size_t const released =
      (sent + expected.size()) * sizeof(int) + expected.size() * sizeof(double);
  AMREX_ALWAYS_ASSERT(before.host == after.host + released &&
                      before.device == after.device &&
                      before.pinned == after.pinned);

  amrex::Gpu::DeviceVector<double> source(masses.size()),
      target_values(expected.size());
  amrex::Gpu::copy(amrex::Gpu::hostToDevice, masses.begin(), masses.end(),
                   source.begin());
  auto const routed = routes.RouteDevice(source);
  AMREX_ALWAYS_ASSERT(routed.size == expected.size());
  auto* output = target_values.data();
  amrex::ParallelFor(
      static_cast<int>(routed.size),
      [=] AMREX_GPU_DEVICE(int i) noexcept { output[i] = routed[i]; });
  std::vector<double> actual(expected.size());
  amrex::Gpu::streamSynchronize();
  if (!actual.empty())
    amrex::Gpu::copy(amrex::Gpu::deviceToHost, target_values.begin(),
                     target_values.end(), actual.begin());
  AMREX_ALWAYS_ASSERT(actual == expected);
}

void CheckOneWayVolumeQueries() {
  namespace pd = amrex::ParallelDescriptor;
  if (pd::NProcs() < 2)
    return;

  // Each link crosses the same partition. Only the slot owner sends
  // queries. Its peer replies, and any other ranks exchange zero records.
  amrex::Box const domain(amrex::IntVect(0), amrex::IntVect(7, 3, 3));
  std::array<amrex::Real, 3> const lo{0., 0., 0.}, hi{8., 4., 4.};
  amrex::Array<int, 3> const periodic{0, 0, 0};
  amrex::Geometry const geometry(domain, amrex::RealBox(lo, hi), 0, periodic);
  amrex::BoxArray boxes(domain);
  boxes.maxSize(4);
  int const left = boxes[0].smallEnd(0) == 0 ? 0 : 1;
  amrex::DistributionMapping const mapping(amrex::Vector<int>{left, 1 - left});
  std::vector<lbm3d::case_io::TransportSourceData> sources;
  if (pd::MyProc() == 0) {
    for (int y : {2, 1}) {
      auto& source = sources.emplace_back();
      source.source_cell = {3, y, 1};
      source.incoming_direction = 1;
      // Distinct paths for one address contribute one routed volume.
      source.targets = {{{4, y, 1}, 1, {0.25, {0.125, 0.125, 0.125}}},
                        {{4, y, 1}, 1, {0.75, {0.375, 0.375, 0.375}}}};
    }
    // A second direction on the same source must also mask its predecessor.
    auto& diagonal = sources.emplace_back();
    diagonal.source_cell = {3, 1, 1};
    diagonal.incoming_direction = 7;
    diagonal.targets = {{{4, 2, 1}, 7, {1., {0.5, 0.5, 0.5}}}};
  }
  lbm3d::ibm::ReflectedTargetRoutes even_routes(sources, boxes, mapping,
                                                geometry, true);
  // Even AA writes the predecessor on rank zero, not the target on rank one.
  // Include an incorrect box hint and a missing predecessor in the fallback.
  lbm3d::ibm::detail::LocalReflectedSources const local(sources, boxes,
                                                        mapping);
  for (int grid : {left, 1 - left, -1}) {
    lbm3d::ibm::ReflectedRowCandidate const hints[] = {
        {{3, 1, 1}, {}, grid}, {{4, 1, 1}, {}, 1 - left}};
    lbm3d::ibm::ReflectedTargetRoutes hinted(local, geometry, true, nullptr,
                                             nullptr, hints);
    AMREX_ALWAYS_ASSERT(hinted.TargetCount() == even_routes.TargetCount());
  }
  lbm3d::ibm::ReflectedTargetRoutes odd_routes(even_routes, boxes, mapping,
                                               geometry);
  lbm3d::ibm::ReflectedRowInputs const inputs(sources, {}, even_routes, boxes,
                                              mapping);
  for (bool even : {true, false}) {
    auto& routes = even ? even_routes : odd_routes;
    lbm3d::ibm::ReflectedTargetRows rows(inputs, routes, boxes, mapping,
                                         geometry, even);
    std::size_t const targets = pd::MyProc() == (even ? 0 : 1) ? 3u : 0u;
    std::size_t const sent = even ? 0u : sources.size();
    lbm3d::ibm::detail::ReflectedStorage before, after;
    routes.AddStorage(before);
    routes.ReleaseHostTargets();
    routes.AddStorage(after);
    // The static audit borrows masses. Only CheckRoutes materializes doubles.
    std::size_t const released =
        (even ? 0u : targets) * sizeof(lbm3d::ibm::ReflectedTargetRoute) +
        (targets + sent) * sizeof(int);
    AMREX_ALWAYS_ASSERT(before.host == after.host + released &&
                        before.device == after.device &&
                        before.pinned == after.pinned);
    AMREX_ALWAYS_ASSERT(routes.TargetRoutes().empty() &&
                        routes.TargetCount() == targets);
    AMREX_ALWAYS_ASSERT(routes.SourceRoutes().size() == sources.size());
    for (int i = 0; i < static_cast<int>(sources.size()); ++i) {
      auto const& route = routes.SourceRoutes()[i];
      AMREX_ALWAYS_ASSERT(route.source_route_index == i &&
                          route.source_cell[1] == (i == 2 ? 2 : 1) &&
                          route.incoming_direction == (i == 1 ? 7 : 1) &&
                          route.slot_cell[0] == (even ? 3 : 4));
    }
    routes.ReleaseRouteRecords();
    AMREX_ALWAYS_ASSERT(routes.SourceRoutes().empty() &&
                        routes.TargetCount() == targets);
    AMREX_ALWAYS_ASSERT(rows.Rows().size() == targets);
    for (auto const& row : rows.Rows()) {
      AMREX_ALWAYS_ASSERT(row.target_volume == 1. &&
                          row.explicit_volume == 1. &&
                          !row.has_implicit_predecessor);
    }
  }

  // No explicit route can restore a direction lost in the remote proposal.
  // Two adjacent cells each send five +x links, sharing two targets.
  sources.clear();
  std::vector<lbm3d::SurfelBoxData> fluid;
  if (pd::MyProc() == 0) {
    auto& block = fluid.emplace_back();
    block.box_id = left;
    for (int y : {1, 2})
      block.fluid_cells.push_back({{3, y, 1}, 1., {}});
  }
  lbm3d::ibm::ReflectedTargetRoutes routes(sources, boxes, mapping, geometry,
                                           false);
  lbm3d::ibm::ReflectedTargetRows rows(sources, fluid, routes, boxes, mapping,
                                       geometry, false);
  if (pd::MyProc() == 1) {
    AMREX_ALWAYS_ASSERT(rows.Rows().size() == 10);
    std::vector<int> directions;
    for (auto const& row : rows.Rows()) {
      AMREX_ALWAYS_ASSERT(row.has_implicit_predecessor &&
                          row.implicit_volume == 1.);
      if (row.target_cell == lbm3d::case_io::CellIndex{4, 2, 1})
        directions.push_back(row.outgoing_direction);
    }
    AMREX_ALWAYS_ASSERT((directions == std::vector<int>{1, 7}));
  }

  // Block the first direction queried for {3,1,1}. The other four remote
  // rows sharing this predecessor must still receive its implicit volume.
  if (pd::MyProc() == 0) {
    auto& blocked = sources.emplace_back();
    blocked.source_cell = {3, 1, 1};
    blocked.incoming_direction = 9;
    blocked.targets = {{{4, 0, 1}, 9, {1., {0.5, 0.5, 0.5}}}};
  }
  lbm3d::ibm::ReflectedTargetRoutes mixed_routes(sources, boxes, mapping,
                                                 geometry, false);
  lbm3d::ibm::ReflectedTargetRows mixed_rows(sources, fluid, mixed_routes,
                                             boxes, mapping, geometry, false);
  if (pd::MyProc() == 1) {
    auto const& result = mixed_rows.Rows();
    AMREX_ALWAYS_ASSERT(result.size() == 10);
    auto const& first = result.front();
    AMREX_ALWAYS_ASSERT(
        first.outgoing_direction == 9 && !first.has_implicit_predecessor &&
        first.implicit_volume == 0. && first.explicit_volume == 1.);
    for (std::size_t i = 1; i < result.size(); ++i)
      AMREX_ALWAYS_ASSERT(result[i].has_implicit_predecessor &&
                          result[i].implicit_volume == 1. &&
                          result[i].explicit_volume == 0.);
  }
}

// Give alternate links a corrective mass. Check physical rows independently
// of both device tables, including blocked slots and untouched components.
void CheckSlotPair(
    lbm3d::ibm::ReflectedTargetRows const& rows,
    lbm3d::ibm::ReflectedTargetRoutes& routes,
    std::vector<lbm3d::case_io::TransportSourceData> const& sources,
    amrex::BoxArray const& boxes, amrex::DistributionMapping const& mapping,
    amrex::Geometry const& geometry, bool even) {
  namespace lattice = lbm3d::d3q19;
  namespace ibm = lbm3d::ibm;
  using Writer = ibm::ReflectedTargetWriter;
  std::vector<lbm3d::case_io::TransportSourceData> extra;
  for (auto const& source : sources)
    if (source.incoming_direction % 2)
      extra.push_back(source);
  ibm::ReflectedTargetRoutes correction(extra, boxes, mapping, geometry, even);
  auto masses = [](auto const& plan, double scale) {
    std::vector<double> host;
    for (auto const& route : plan.SourceRoutes())
      host.push_back(scale * route.incoming_direction);
    amrex::Gpu::DeviceVector<double> result(host.size());
    amrex::Gpu::copy(amrex::Gpu::hostToDevice, host.begin(), host.end(),
                     result.begin());
    return result;
  };
  auto base = masses(routes, 1.);
  auto addition = masses(correction, 0.125);
  lbm3d::DistributionFab state(boxes, mapping, lattice::ndir, 0);
  state.setVal(-1.);
  std::vector<lbm3d::case_io::CellIndex> const cells;
  Writer writer(rows, ibm::detail::ReflectedSampleIndex(cells), state,
                routes.TargetCount(), Writer::Samples::Borrow, &correction);
  writer.PrepareImplicit({});
  auto const returned = correction.RouteDevice(addition);
  writer.Apply(state, routes.RouteDevice(base), &returned);
  auto const weights = lbm3d::detail::MakePopulationStencil().weights;
  for (int id : state.IndexArray()) {
    auto const& box = boxes[id];
    std::vector<lbm3d::Population> expected(box.numPts() * lattice::ndir, -1.);
    auto place = [&](auto const& cell, int q, double value) {
      amrex::IntVect const iv(cell);
      if (box.contains(iv))
        expected[q * box.numPts() + box.index(iv)] =
            lbm3d::EncodePopulation(value, weights[q]);
    };
    for (auto const& row : rows.Rows()) {
      int const q = lattice::opposite[row.outgoing_direction];
      place(row.slot_cell, row.slot_component, q + (q % 2 ? q * 0.125 : 0.));
    }
    for (auto const& link : rows.Blocked())
      place(link.slot, link.component, weights[link.component]);
    AMREX_ALWAYS_ASSERT(
        lbm3d::test::PackValidBox<lbm3d::Population>(state, id) == expected);
  }
}

// One fluid cell reflects all 18 links. All other cells are solid, including
// the periodic seam and both sides of the optional rank boundary.
void CheckSolidLinks() {
  namespace pd = amrex::ParallelDescriptor;
  namespace lattice = lbm3d::d3q19;
  using Cell = lbm3d::case_io::CellIndex;
  amrex::Box const domain(amrex::IntVect(0), amrex::IntVect(7, 3, 3));
  std::array<amrex::Real, 3> const lo{0., 0., 0.}, hi{8., 4., 4.};
  amrex::Array<int, 3> const periodic{0, 1, 1};
  amrex::Geometry const geometry(domain, amrex::RealBox(lo, hi), 0, periodic);
  amrex::BoxArray boxes(domain);
  boxes.maxSize(4);
  int const right = pd::NProcs() > 1 ? 1 : 0;
  amrex::Vector<int> owners;
  std::vector<lbm3d::SurfelBoxData> solids;
  Cell const center{1, 1, 1};
  for (int id = 0; id < boxes.size(); ++id) {
    owners.push_back(boxes[id].smallEnd(0) ? right : 0);
    if (owners.back() != pd::MyProc())
      continue;
    auto& block = solids.emplace_back();
    block.box_id = id;
    for (amrex::BoxIterator it(boxes[id]); it.ok(); ++it)
      if (it().toArray() != center)
        block.fluid_cells.push_back({it().toArray(), 0., {}});
  }
  amrex::DistributionMapping const mapping(owners);
  std::vector<lbm3d::case_io::TransportSourceData> sources;
  if (pd::MyProc() == 0) {
    for (int q = 1; q < lattice::ndir; ++q) {
      auto& source = sources.emplace_back();
      source.source_cell = center;
      source.incoming_direction = q;
      source.targets = {{center, lattice::opposite[q], {1., {}}}};
    }
  }
  for (bool invalid : {false, true}) {
    // An explicit arrival must still fail on a completely pruned target.
    if (invalid && pd::MyProc() == 0)
      sources.front().targets.push_back({{5, 1, 1}, 1, {0.125, {}}});
    for (bool even : {true, false}) {
      lbm3d::ibm::ReflectedTargetRoutes routes(sources, boxes, mapping,
                                               geometry, even);
      lbm3d::ibm::ReflectedRowInputs inputs(sources, solids, routes, boxes,
                                            mapping);
      inputs.isolate_solid = true;
      auto const candidates = inputs.BaseCandidates(geometry, boxes);
      auto mask = [&](Cell const& cell) {
        for (auto const& row : candidates)
          if (row.target == cell)
            return row.directions.Bits();
        return 0;
      };
      int positive_x = 0;
      for (int q = 1; q < lattice::ndir; ++q)
        if (lattice::cx[q] > 0)
          positive_x |= 1 << q;
      // Only exterior or remote predecessors survive in these solid cells.
      if (pd::MyProc() == 0)
        AMREX_ALWAYS_ASSERT(mask({0, 3, 3}) == positive_x);
      if (right && pd::MyProc() <= right)
        AMREX_ALWAYS_ASSERT(mask({4, 1, 1}) == positive_x);
      for (auto const& row : candidates) {
        AMREX_ALWAYS_ASSERT(row.directions.Bits() != 0);
        AMREX_ALWAYS_ASSERT(row.target != Cell({5, 1, 1}));
      }
      std::string failure;
      try {
        lbm3d::ibm::ReflectedTargetRows rows(inputs, routes, boxes, mapping,
                                             geometry, even, candidates);
        AMREX_ALWAYS_ASSERT(rows.Rows().size() == sources.size());
        AMREX_ALWAYS_ASSERT(rows.Blocked().size() == sources.size());
        for (auto const& row : rows.Rows())
          AMREX_ALWAYS_ASSERT(row.target_cell == center &&
                              row.explicit_volume == 1. &&
                              !row.has_implicit_predecessor);
        if (!invalid && pd::NProcs() == 1)
          CheckSlotPair(rows, routes, sources, boxes, mapping, geometry, even);
      } catch (std::runtime_error const& error) {
        failure = error.what();
      }
      if (invalid) {
        auto const expected = "volume mismatch on rank " +
                              std::to_string(right) +
                              " target=5,1,1 q=1 explicit=0.125";
        AMREX_ALWAYS_ASSERT(failure.find(expected) != std::string::npos);
      } else {
        AMREX_ALWAYS_ASSERT(failure.empty());
      }
    }
  }
}

void CheckRowFailureIsCollective(TestMesh const& mesh, bool old_step_even) {
  auto const& boxes = mesh.layout.boxes;
  auto const& mapping = mesh.layout.mapping;
  int first_box = -1;
  for (int index = 0; index < boxes.size(); ++index) {
    if (mapping[index] == 0) {
      first_box = index;
      break;
    }
  }
  AMREX_ALWAYS_ASSERT(first_box >= 0);
  std::vector<lbm3d::SurfelBoxData> surfel_boxes;
  if (amrex::ParallelDescriptor::MyProc() == 0) {
    amrex::Box const box = boxes[first_box];
    auto const& lo = box.smallEnd();
    lbm3d::SurfelBoxData data;
    data.box_id = first_box;
    double const volume = mesh.geometry.CellSize(0) *
                          mesh.geometry.CellSize(1) * mesh.geometry.CellSize(2);
    data.fluid_cells.push_back(
        {{lo[0] + 3, lo[1] + 3, lo[2] + 3}, 0.5 * volume, {0.0, 0.0, 0.0}});
    surfel_boxes.push_back(std::move(data));
  }
  std::vector<lbm3d::case_io::TransportSourceData> const sources;
  lbm3d::ibm::ReflectedTargetRoutes routes(sources, boxes, mapping,
                                           mesh.geometry, old_step_even);
  std::string error;
  try {
    lbm3d::ibm::ReflectedTargetRows rows(sources, surfel_boxes, routes, boxes,
                                         mapping, mesh.geometry, old_step_even);
  } catch (std::runtime_error const& failure) {
    error = failure.what();
  }
  AMREX_ALWAYS_ASSERT(error.find("Reflected target row volume mismatch") !=
                      std::string::npos);
  AMREX_ALWAYS_ASSERT(error.find("on rank 0") != std::string::npos);
}

void CheckImplicitPopulationRejected(TestMesh const& mesh, bool old_step_even,
                                     bool sparse) {
  if (amrex::ParallelDescriptor::NProcs() != 1) {
    return;
  }
  lbm3d::LBM3D solver(0.06, {}, InitialCase(), mesh.geometry, mesh.layout);
  solver.InitData();
  auto const& state = solver.DistributionState();
  int const box_id = state.IndexArray().front();
  auto const& box = state.boxArray()[box_id];
  lbm3d::case_io::CellIndex cell{box.smallEnd(0) + box.length(0) / 2,
                                 box.smallEnd(1) + box.length(1) / 2,
                                 box.smallEnd(2) + box.length(2) / 2};
  if (mesh.geometry.isPeriodic(0))
    cell[0] = mesh.geometry.Domain().smallEnd(0);
  std::array<double, 3> centroid{};
  double volume = 1.0;
  for (int axis = 0; axis < 3; ++axis) {
    centroid[axis] =
        mesh.geometry.ProbLo(axis) +
        (cell[axis] - mesh.geometry.Domain().smallEnd(axis) + 0.5) *
            mesh.geometry.CellSize(axis);
    volume *= mesh.geometry.CellSize(axis);
  }
  // A local record can group fluid cells from another valid box.
  int const hint = old_step_even ? state.IndexArray().back() : box_id;
  lbm3d::SurfelBoxData surfel_box{hint, {{cell, volume, centroid}}, {}};
  std::vector<lbm3d::case_io::TransportSourceData> const sources;
  lbm3d::ibm::ReflectedTargetRoutes routes(sources, state.boxArray(),
                                           state.DistributionMap(),
                                           mesh.geometry, old_step_even);
  lbm3d::ibm::ReflectedTargetRows rows(
      sources, {surfel_box}, routes, state.boxArray(), state.DistributionMap(),
      mesh.geometry, old_step_even);
  std::vector<lbm3d::case_io::CellIndex> sample_cells;
  for (auto const& row : rows.Rows()) {
    if (row.has_implicit_predecessor) {
      sample_cells.push_back(row.implicit_predecessor_cell);
    }
  }
  auto const requests = sample_cells.size();
  std::sort(sample_cells.begin(), sample_cells.end());
  sample_cells.erase(std::unique(sample_cells.begin(), sample_cells.end()),
                     sample_cells.end());
  AMREX_ALWAYS_ASSERT(!sample_cells.empty());
  // The direct writer accepts arbitrary slot order and uses the first copy.
  std::reverse(sample_cells.begin(), sample_cells.end());
  if (sparse)
    sample_cells.resize(requests + 1, sample_cells.front());
  else
    sample_cells.push_back(sample_cells.front());
  lbm3d::ibm::ReflectedTargetWriter writer(rows, sample_cells, state, 0);
  using Writer = lbm3d::ibm::ReflectedTargetWriter;
  static_assert(sizeof(Writer::ImplicitRequest) == 8);
  lbm3d::ibm::detail::ReflectedStorage bytes;
  writer.AddStorage(bytes);
  // Standalone snapshots own one double per request and one first-error key.
  AMREX_ALWAYS_ASSERT(bytes.device ==
                      rows.Rows().size() * sizeof(Writer::SlotJob) +
                          rows.Blocked().size() * sizeof(Writer::SolidSlot) +
                          requests * (8 + sizeof(double)) +
                          12 * std::min(requests, sample_cells.size()) +
                          sizeof(int));
  std::vector<lbm3d::ibm::PostCollisionCellValues> values(sample_cells.size());
  auto fill = [&](double value) {
    for (auto& sample : values)
      for (double& population : sample.populations)
        population = value;
    // The duplicate sample at the end must never replace the first one.
    for (double& population : values.back().populations)
      population = -1.;
  };
  fill(0.1);
  amrex::Gpu::DeviceVector<lbm3d::ibm::PostCollisionCellValues> device(
      values.size());
  auto prepare = [&]() {
    amrex::Gpu::copy(amrex::Gpu::hostToDevice, values.begin(), values.end(),
                     device.begin());
    writer.PrepareImplicit(device);
  };
  prepare();
  int checked = 0;
  for (auto const& row : rows.Rows()) {
    if (!row.has_implicit_predecessor)
      continue;
    auto const position = std::find(sample_cells.begin(), sample_cells.end(),
                                    row.implicit_predecessor_cell) -
                          sample_cells.begin();
    std::string const address =
        "cell=(" + std::to_string(row.implicit_predecessor_cell[0]) + "," +
        std::to_string(row.implicit_predecessor_cell[1]) + "," +
        std::to_string(row.implicit_predecessor_cell[2]) +
        ") q=" + std::to_string(row.outgoing_direction);
    auto expect_rejection = [&]() {
      bool rejected = false;
      try {
        prepare();
      } catch (std::runtime_error const& error) {
        rejected = std::string(error.what()).find(address) != std::string::npos;
      }
      AMREX_ALWAYS_ASSERT(rejected);
    };
    if (!checked) {
      // Simultaneous failures must report the first implicit row.
      fill(-1.);
      expect_rejection();
      fill(0.1);
    }
    for (double invalid : {-0.01, std::numeric_limits<double>::quiet_NaN(),
                           std::numeric_limits<double>::infinity()}) {
      values[position].populations[row.outgoing_direction] = invalid;
      expect_rejection();
    }
    values[position].populations[row.outgoing_direction] = 0.1;
    ++checked;
  }
  AMREX_ALWAYS_ASSERT(checked > 1);
  prepare();

  // Each sample and physical direction has a distinct value. Both AA
  // mappings must write exactly the same slots from direct and copied input.
  for (std::size_t i = 0; i + 1 < values.size(); ++i)
    for (int q = 0; q < lbm3d::d3q19::ndir; ++q)
      values[i].populations[q] = 1. + i + q / 32.;
  prepare();
  static_assert(sizeof(Writer::SlotJob) == 48);
  lbm3d::ibm::detail::ReflectedSampleIndex const samples(sample_cells);
  Writer direct(rows, samples, state, 0, Writer::Samples::Borrow);
  direct.PrepareImplicit(device);
  lbm3d::DistributionFab copied(state.boxArray(), state.DistributionMap(),
                                state.nComp(), 0);
  lbm3d::DistributionFab borrowed(state.boxArray(), state.DistributionMap(),
                                  state.nComp(), 0);
  copied.setVal(0.);
  borrowed.setVal(0.);
  writer.Apply(copied, {});
  direct.Apply(borrowed, {});
  using lbm3d::test::PackValidBox;
  for (int id : state.IndexArray())
    AMREX_ALWAYS_ASSERT(PackValidBox<lbm3d::Population>(copied, id) ==
                        PackValidBox<lbm3d::Population>(borrowed, id));
}

} // namespace

int main(int argc, char* argv[]) {
  amrex::Initialize(argc, argv);
  {
    CheckRecordLimits();
    CheckAppendPayload();
    CheckShiftAtIndexLimits();
    CheckOneWayVolumeQueries();
    CheckSolidLinks();
    auto const mesh = ReadTestMesh();
    CheckRoutes(mesh, true);
    CheckRoutes(mesh, false);
    CheckRowFailureIsCollective(mesh, true);
    CheckRowFailureIsCollective(mesh, false);
    for (bool sparse : {false, true}) {
      CheckImplicitPopulationRejected(mesh, true, sparse);
      CheckImplicitPopulationRejected(mesh, false, sparse);
    }
  }
  amrex::Finalize();
}
