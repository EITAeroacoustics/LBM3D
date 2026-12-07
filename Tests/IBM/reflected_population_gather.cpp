#include "TestMesh.H"
#include <CaseData.H>
#include <PhysicalPopulations.H>

#include <InitialStateWriter.H>
#include <LBM3D.H>
#include <PostCollisionCellSampler.H>
#include <ReflectedPopulationGather.H>
#include <SurfelGrid.H>

#include <AMReX.H>
#include <AMReX_MFIter.H>
#include <AMReX_ParallelDescriptor.H>

#include <mpi.h>

#include <algorithm>
#include <array>
#include <cstring>
#include <map>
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

void CheckGather(TestMesh const& mesh, bool forced) {
  lbm3d::LBM3D solver(0.06, InitialCase(forced), mesh.geometry, mesh.layout);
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
  AMREX_ALWAYS_ASSERT_WITH_MESSAGE(local_cell[0] >= 0,
                                   "Every gather test rank needs a valid box.");
  std::vector<int> gathered_cells(3 * ranks);
  BL_MPI_REQUIRE(MPI_Allgather(local_cell.data(), 3, MPI_INT,
                               gathered_cells.data(), 3, MPI_INT, comm));
  using DirectionRequest =
      lbm3d::ibm::ReflectedPopulationGather::DirectionRequest;
  std::vector<DirectionRequest> requested;
  std::map<std::array<int, 3>, int> requested_masks;
  for (int owner = 0; owner < ranks; ++owner) {
    std::array<int, 3> const cell{gathered_cells[3 * owner],
                                  gathered_cells[3 * owner + 1],
                                  gathered_cells[3 * owner + 2]};
    for (int q : {0, owner + 1, 18}) {
      requested.push_back({cell, q});
      requested_masks[cell] |= 1 << q;
    }
  }
  std::reverse(requested.begin(), requested.end());
  requested.push_back(requested.front());
  lbm3d::ibm::ReflectedPopulationGather gather(state, requested);
  auto const& cells = gather.Cells();
  std::vector<std::array<int, 3>> owned_cells;
  for (auto const& cell : cells) {
    if (lbm3d::ibm::detail::OwnerOfCell(cell, state.boxArray(),
                                        state.DistributionMap()) == rank) {
      owned_cells.push_back(cell);
    }
  }
  lbm3d::ibm::PostCollisionCellSampler local_sampler(state, owned_cells);

  for (int step = 0; step < 3; ++step) {
    auto const physical = solver.MakePhysicalPopulationReader();
    auto const& actual = gather.Gather(physical, solver.RelaxationTime());
    std::vector<lbm3d::ibm::PostCollisionCellValues> local_values(
        local_sampler.Cells().size());
    local_sampler.Sample(physical, solver.RelaxationTime(), local_values);
    for (std::size_t index = 0; index < cells.size(); ++index) {
      int const owner = lbm3d::ibm::detail::OwnerOfCell(
          cells[index], state.boxArray(), state.DistributionMap());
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
    CheckGather(mesh, false);
    CheckGather(mesh, true);
  }
  amrex::Finalize();
}
