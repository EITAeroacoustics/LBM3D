#include "TestMesh.H"
#include <CaseData.H>
#include <PhysicalPopulations.H>

#include <InitialStateWriter.H>
#include <LBM3D.H>
#include <PostCollisionCellSampler.H>
#include <LocalBoxJobs.H>
#include <MpiOffsets.H>
#include <ReflectedPopulationGather.H>

#include <AMReX.H>
#include <AMReX_MFIter.H>
#include <AMReX_ParallelDescriptor.H>

#include <mpi.h>

#include <algorithm>
#include <array>
#include <cstring>
#include <map>
#include <utility>
#include <vector>

namespace {

lbm3d::CaseDefinition InitialCase(bool forced) {
  lbm3d::CaseDefinition definition;
  definition.initial_condition = [](lbm3d::InitialStateWriter& writer) {
    writer.Fill([] AMREX_GPU_DEVICE(int i, int j, int k) noexcept {
      return lbm3d::MacroscopicState{1.0 + 1.0e-4 * (i + j + k),
                                     0.001 * (i - 4), 0.0007 * (j - 4),
                                     0.0003 * (k - 4)};
    });
  };
  if (forced) {
    definition.uniform_body_force = {2.0e-5, -1.0e-5, 0.5e-5};
  }
  return definition;
}

// Visit local boxes backwards twice. The output must be grouped in increasing
// FAB order, with each box's original request order and first-use IDs intact.
void CheckLocalOrder(lbm3d::DistributionFab const& state) {
  int const n = state.local_size();
  lbm3d::ibm::detail::LocalBoxJobs order(state, 2 * n);
  for (int pass = 0; pass < 2; ++pass)
    for (int i = n - 1; i >= 0; --i) {
      int const grid = state.IndexArray()[i];
      auto const box = state.boxArray()[grid];
      std::array<int, 3> const cell{box.smallEnd(0), box.smallEnd(1),
                                    box.smallEnd(2)};
      // A stale ID must not redirect the job or change its upload order.
      if (pass == 0) {
        AMREX_ALWAYS_ASSERT(!order.Add(cell, state.boxArray().size()));
        if (n > 1)
          AMREX_ALWAYS_ASSERT(
              !order.Add(cell, state.IndexArray()[(i + 1) % n]));
      }
      bool const local = pass == 0 ? order.Add(cell) : order.Add(cell, grid);
      AMREX_ALWAYS_ASSERT(local);
    }
  lbm3d::detail::BoundaryPlan<int> plan;
  int next = 0;
  auto boxes = order.Upload(plan, [&](int& job, std::size_t index, int local) {
    AMREX_ALWAYS_ASSERT(index == std::size_t(next) &&
                        local == n - 1 - next % n);
    job = next++;
  });
  AMREX_ALWAYS_ASSERT(boxes == std::size_t(n) && next == 2 * n);
  std::vector<int> ids(plan.size());
  if (n)
    amrex::Gpu::copy(amrex::Gpu::deviceToHost, plan.data(),
                     plan.data() + plan.size(), ids.begin());
  for (int i = 0; i < n; ++i)
    AMREX_ALWAYS_ASSERT(ids[2 * i] == n - 1 - i &&
                        ids[2 * i + 1] == 2 * n - 1 - i);

  // Two directions on the last FAB, one on the first, none in between.
  // Check both tables against the known order, including an idle plan.
  for (bool active : {false, true}) {
    if (active && n < 2)
      continue;
    lbm3d::ibm::detail::LocalBoxJobs paired(state, active ? 3 : 0, 2);
    if (active) {
      for (int local : {n - 1, 0}) {
        int const grid = state.IndexArray()[local];
        auto const box = state.boxArray()[grid];
        auto const& lo = box.smallEnd();
        AMREX_ALWAYS_ASSERT(paired.Add({lo[0], lo[1], lo[2]}, grid));
        if (local)
          paired.RepeatCell();
      }
    }
    using Slot = std::array<int, 2>;
    lbm3d::detail::BoundaryPlan<Slot> slots;
    lbm3d::detail::BoundaryPlan<int> ranges;
    auto const used = paired.UploadPair(
        slots, ranges, [](std::size_t i) { return i != 1; },
        [](Slot& s, std::size_t i, int local) { s = {local, int(i + 1)}; },
        [](int& first, std::size_t i, int) { first = int(3 * i); });
    AMREX_ALWAYS_ASSERT(used == (active ? 2u : 0u));
    if (!active) {
      AMREX_ALWAYS_ASSERT(slots.empty() && ranges.empty());
      continue;
    }
    AMREX_ALWAYS_ASSERT(slots.size() == 3 && ranges.size() == 3);
    std::array<Slot, 3> actual;
    std::array<int, 3> first;
    amrex::Gpu::copy(amrex::Gpu::deviceToHost, slots.data(), slots.data() + 3,
                     actual.begin());
    amrex::Gpu::copy(amrex::Gpu::deviceToHost, ranges.data(), ranges.data() + 3,
                     first.begin());
    std::array<Slot, 3> const expected{{{0, 3}, {n - 1, 1}, {n - 1, 2}}};
    AMREX_ALWAYS_ASSERT(actual == expected);
    AMREX_ALWAYS_ASSERT(first[0] == 6 && first[1] == 0 && first[2] == 3);
  }
}

void CheckRankOrder() {
  // Interleave first and last destinations. Their values must remain in
  // descending order. Intermediate ranks have no records.
  int const ranks = amrex::ParallelDescriptor::NProcs();
  lbm3d::ibm::detail::RankedRecords<int> records;
  for (int pass : {1, 0})
    for (int r = ranks - 1; r >= 0; --r)
      if (r == 0 || r == ranks - 1)
        records.emplace_back(r, 2 * r + pass);
  std::vector<int> values;
  auto offsets =
      lbm3d::ibm::detail::GroupByRank(std::move(records), values, 19);
  AMREX_ALWAYS_ASSERT(offsets.size() == std::size_t(ranks) + 1 &&
                      offsets.front() == 0 &&
                      values.size() == std::size_t(offsets.back()));
  for (int r = 0; r < ranks; ++r) {
    int const i = offsets[r];
    if (r == 0 || r == ranks - 1) {
      AMREX_ALWAYS_ASSERT(offsets[r + 1] == i + 2 && values[i] == 2 * r + 1 &&
                          values[i + 1] == 2 * r);
    } else {
      AMREX_ALWAYS_ASSERT(offsets[r + 1] == i);
    }
  }
}

void CheckGather(TestMesh const& mesh, bool forced) {
  lbm3d::LBM3D solver(0.06, {}, InitialCase(forced), mesh.geometry,
                      mesh.layout);
  solver.InitData();
  auto const& state = solver.DistributionState();
  if (!forced)
    CheckLocalOrder(state);
  int const ranks = amrex::ParallelDescriptor::NProcs();
  int const rank = amrex::ParallelDescriptor::MyProc();
  MPI_Comm const comm = amrex::ParallelDescriptor::Communicator();

  std::array<int, 3> local_cell{-1, -1, -1};
  for (amrex::MFIter mfi(state, false); mfi.isValid(); ++mfi) {
    auto const& box = mfi.validbox();
    local_cell = {box.smallEnd(0), box.smallEnd(1), box.smallEnd(2)};
    break;
  }
  AMREX_ALWAYS_ASSERT_WITH_MESSAGE(local_cell[0] >= 0,
                                   "Every gather test rank needs a valid box.");
  std::vector<int> gathered_cells(3 * ranks);
  BL_MPI_REQUIRE(MPI_Allgather(local_cell.data(), 3, MPI_INT,
                               gathered_cells.data(), 3, MPI_INT, comm));
  using DirectionRequest =
      lbm3d::ibm::ReflectedPopulationGather::DirectionRequest;
  std::vector<DirectionRequest> requested;
  std::map<std::array<int, 3>, int> requested_masks;
  // The allgather identifies the owning rank independently of the lookup
  // used by the production plan.
  std::map<std::array<int, 3>, int> owners;
  for (int owner = 0; owner < ranks; ++owner) {
    std::array<int, 3> const cell{gathered_cells[3 * owner],
                                  gathered_cells[3 * owner + 1],
                                  gathered_cells[3 * owner + 2]};
    owners.emplace(cell, owner);
    for (int q : {0, owner + 1, 18}) {
      requested.push_back({cell, q});
      requested_masks[cell] |= 1 << q;
    }
  }
  AMREX_ALWAYS_ASSERT(owners.size() == std::size_t(ranks));
  std::reverse(requested.begin(), requested.end());
  requested.push_back(requested.front());
  lbm3d::ibm::ReflectedPopulationGather gather(state, requested);
  auto const cells = gather.Cells();
  std::vector<std::array<int, 3>> owned_cells;
  for (auto const& cell : cells) {
    if (owners.at(cell) == rank) {
      owned_cells.push_back(cell);
    }
  }
  lbm3d::ibm::PostCollisionCellSampler local_sampler(state, owned_cells);

  AMREX_ALWAYS_ASSERT(local_sampler.Cells() == owned_cells);
  lbm3d::ibm::detail::ReflectedStorage standalone, before, after;
  local_sampler.AddStorage(standalone);
  AMREX_ALWAYS_ASSERT(standalone.host ==
                      owned_cells.size() * sizeof(cells.front()));
  gather.AddStorage(before);
  gather.ReleaseCellMetadata();
  gather.AddStorage(after);
  AMREX_ALWAYS_ASSERT(gather.Cells().empty());
  AMREX_ALWAYS_ASSERT(before.host ==
                      after.host + cells.size() * sizeof(cells.front()));
  AMREX_ALWAYS_ASSERT(before.device == after.device &&
                      before.pinned == after.pinned);

  // Only rank 0 requests a remote direction. Rank 1 only serves it;
  // remaining ranks have neither imports nor exports.
  std::vector<DirectionRequest> sparse;
  if (rank == 0 && ranks > 1)
    sparse.push_back(
        {{gathered_cells[3], gathered_cells[4], gathered_cells[5]}, 18});
  lbm3d::ibm::ReflectedPopulationGather one_way(state, sparse);
  // A remote predecessor used only on odd steps has no even payload.
  // Duplicate requests shared with the gradient must survive both steps.
  if (!sparse.empty()) {
    lbm3d::ibm::ReflectedPopulationGather::DirectionMask gradient, odd;
    gradient.Add(0);
    gradient.Add(2);
    gradient.Add(2);
    odd.Add(18);
    sparse.front() = {sparse.front().cell, gradient, odd};
    sparse.push_back({sparse.front().cell, 0, true});
  }
  lbm3d::ibm::ReflectedPopulationGather phased(state, sparse);
  phased.ReleaseCellMetadata();

  // Each owner needs q=18 only on odd steps. The other ranks need q=0
  // on both steps, so exercise consumer and export slots together.
  using Gather = lbm3d::ibm::ReflectedPopulationGather;
  std::vector<DirectionRequest> shared;
  for (auto const& [cell, owner] : owners)
    shared.emplace_back(cell, owner == rank ? 18 : 0, owner == rank);
  Gather mixed(state, std::move(shared), Gather::LocalValues::Requested);
  AMREX_ALWAYS_ASSERT(mixed.Cells() == cells);

  for (int step = 0; step < 3; ++step) {
    auto const physical = solver.MakePhysicalPopulationReader();
    auto const& device = gather.Gather(physical, solver.RelaxationTime());
    AMREX_ALWAYS_ASSERT(device.size() == cells.size());
    std::vector<lbm3d::ibm::PostCollisionCellValues> actual(device.size());
    amrex::Gpu::copy(amrex::Gpu::deviceToHost, device.begin(), device.end(),
                     actual.begin());
    std::vector<lbm3d::ibm::PostCollisionCellValues> local_values(
        local_sampler.Cells().size());
    auto const& sampled =
        local_sampler.Sample(physical, solver.RelaxationTime());
    amrex::Gpu::copy(amrex::Gpu::deviceToHost, sampled.begin(), sampled.end(),
                     local_values.begin());
    bool const even = step % 2 == 0;
    auto const& combined =
        mixed.Gather(physical, solver.RelaxationTime(), even);
    std::vector<lbm3d::ibm::PostCollisionCellValues> checked(combined.size());
    amrex::Gpu::copy(amrex::Gpu::deviceToHost, combined.begin(), combined.end(),
                     checked.begin());
    for (std::size_t i = 0; i < cells.size(); ++i) {
      bool const local = owners.at(cells[i]) == rank;
      if (local && even)
        continue;
      int const q = local ? 18 : 0;
      AMREX_ALWAYS_ASSERT(checked[i].populations[q] ==
                          actual[i].populations[q]);
    }
    auto const& remote = one_way.Gather(physical, solver.RelaxationTime());
    auto const& active = phased.Gather(physical, solver.RelaxationTime(), even);
    AMREX_ALWAYS_ASSERT(remote.size() == one_way.Cells().size());
    AMREX_ALWAYS_ASSERT(active.size() == remote.size());
    if (!remote.empty()) {
      lbm3d::ibm::PostCollisionCellValues result{};
      amrex::Gpu::copy(amrex::Gpu::deviceToHost, remote.begin(), remote.end(),
                       &result);
      auto const pos =
          std::lower_bound(cells.begin(), cells.end(), sparse.front().cell) -
          cells.begin();
      lbm3d::ibm::PostCollisionCellValues phase{};
      amrex::Gpu::copy(amrex::Gpu::deviceToHost, active.begin(), active.end(),
                       &phase);
      AMREX_ALWAYS_ASSERT(phase.populations[0] == actual[pos].populations[0]);
      AMREX_ALWAYS_ASSERT(phase.populations[2] == actual[pos].populations[2]);
      if (step % 2 != 0)
        AMREX_ALWAYS_ASSERT(phase.populations[18] ==
                            actual[pos].populations[18]);
      AMREX_ALWAYS_ASSERT(std::memcmp(&result.populations[18],
                                      &actual[pos].populations[18],
                                      sizeof(double)) == 0);
    }
    for (std::size_t index = 0; index < cells.size(); ++index) {
      int const owner = owners.at(cells[index]);
      lbm3d::ibm::PostCollisionCellValues expected{};
      if (owner == rank) {
        auto const found =
            std::lower_bound(local_sampler.Cells().begin(),
                             local_sampler.Cells().end(), cells[index]);
        AMREX_ALWAYS_ASSERT(found != local_sampler.Cells().end() &&
                            *found == cells[index]);
        expected = local_values[found - local_sampler.Cells().begin()];
      }
      BL_MPI_REQUIRE(MPI_Bcast(expected.populations, lbm3d::d3q19::ndir,
                               MPI_DOUBLE, owner, comm));
      for (int q = 0; q < lbm3d::d3q19::ndir; ++q) {
        if (requested_masks.at(cells[index]) & (1 << q)) {
          AMREX_ALWAYS_ASSERT(std::memcmp(&actual[index].populations[q],
                                          &expected.populations[q],
                                          sizeof(double)) == 0);
        }
      }
    }
    if (step < 2) {
      solver.AdvanceOneStep();
    }
  }
}

} // namespace

int main(int argc, char* argv[]) {
  amrex::Initialize(argc, argv);
  {
    auto const mesh = ReadTestMesh();
    CheckRankOrder();
    CheckGather(mesh, false);
    CheckGather(mesh, true);
  }
  amrex::Finalize();
}
