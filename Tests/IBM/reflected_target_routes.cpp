#include "TestMesh.H"

#include <CaseData.H>
#include <InitialStateWriter.H>
#include <LBM3D.H>
#include <ReflectedTargetRows.H>
#include <ReflectedTargetRoutes.H>
#include <SurfelGrid.H>

#include <D3Q19.H>

#include <AMReX.H>
#include <AMReX_MFIter.H>
#include <AMReX_ParallelDescriptor.H>

#include <mpi.h>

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
        lbm3d::ibm::detail::ShiftCell({hi_x, 1, 1}, 1, 1, geometry, neighbor));
    AMREX_ALWAYS_ASSERT((neighbor == std::array<int, 3>{lo_x, 1, 1}));
    AMREX_ALWAYS_ASSERT(
        lbm3d::ibm::detail::ShiftCell({lo_x, 1, 1}, 1, -1, geometry, neighbor));
    AMREX_ALWAYS_ASSERT((neighbor == std::array<int, 3>{hi_x, 1, 1}));
  }
}

void CheckRoutes(TestMesh const& mesh, bool old_step_even) {
  lbm3d::LBM3D solver(0.06, InitialCase(), mesh.geometry, mesh.layout);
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
                      {target, 1, {0.5, {0.25, 0.25, 0.25}}}};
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
  for (std::size_t index = 0; index < received.size(); ++index) {
    auto const& address = routes.TargetRoutes()[index];
    AMREX_ALWAYS_ASSERT(received[index] == 1000.0 +
                                               100.0 * address.source_rank +
                                               address.source_route_index);
    lbm3d::case_io::CellIndex expected_slot = address.target_cell;
    if (old_step_even) {
      AMREX_ALWAYS_ASSERT(lbm3d::ibm::detail::ShiftCell(
          address.target_cell, address.outgoing_direction, -1, mesh.geometry,
          expected_slot));
    }
    AMREX_ALWAYS_ASSERT(address.slot_cell == expected_slot);
    AMREX_ALWAYS_ASSERT(
        address.slot_component ==
        (old_step_even ? lbm3d::d3q19::opposite[address.outgoing_direction]
                       : address.outgoing_direction));
    AMREX_ALWAYS_ASSERT(
        lbm3d::ibm::detail::OwnerOfCell(address.slot_cell, state.boxArray(),
                                        state.DistributionMap()) == rank);
    ++local_count;
  }
  int global_count = local_count;
  BL_MPI_REQUIRE(
      MPI_Allreduce(MPI_IN_PLACE, &global_count, 1, MPI_INT, MPI_SUM, comm));
  AMREX_ALWAYS_ASSERT(global_count == 4 * ranks);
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

} // namespace

int main(int argc, char* argv[]) {
  amrex::Initialize(argc, argv);
  {
    CheckShiftAtIndexLimits();
    auto const mesh = ReadTestMesh();
    CheckRoutes(mesh, true);
    CheckRoutes(mesh, false);
    CheckRowFailureIsCollective(mesh, true);
    CheckRowFailureIsCollective(mesh, false);
  }
  amrex::Finalize();
}
