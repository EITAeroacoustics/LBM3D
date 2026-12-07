#include "TestMesh.H"
#include <PhysicalPopulations.H>

#include <InitialStateWriter.H>
#include <LBM3D.H>
#include <PostCollisionCellSampler.H>
#include <SurfelGpuSampler.H>

#include <AMReX.H>
#include <AMReX_MFIter.H>

#include <algorithm>
#include <array>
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

void CheckSampler(TestMesh const& mesh, bool forced) {
  lbm3d::LBM3D solver(0.06, InitialCase(forced), mesh.geometry, mesh.layout);
  solver.InitData();

  std::vector<std::array<int, 3>> requested;
  for (amrex::MFIter mfi(solver.DistributionState(), false); mfi.isValid();
       ++mfi) {
    auto const box = mfi.validbox();
    requested.push_back({box.smallEnd(0), box.smallEnd(1), box.smallEnd(2)});
    requested.push_back({box.bigEnd(0), box.bigEnd(1), box.bigEnd(2)});
  }
  std::reverse(requested.begin(), requested.end());
  if (!requested.empty()) {
    requested.push_back(requested.front());
  }
  lbm3d::ibm::PostCollisionCellSampler sampler(solver.DistributionState(),
                                               requested);
  auto const& cells = sampler.Cells();
  AMREX_ALWAYS_ASSERT(std::is_sorted(cells.begin(), cells.end()));
  AMREX_ALWAYS_ASSERT(std::adjacent_find(cells.begin(), cells.end()) ==
                      cells.end());

  std::vector<lbm3d::ibm::SurfelRequest> directions;
  for (auto const& cell : cells) {
    for (int q = 0; q < lbm3d::d3q19::ndir; ++q) {
      directions.push_back({cell, q});
    }
  }
  lbm3d::ibm::SurfelGpuSampler reference(solver.DistributionState(),
                                         directions);
  for (int step = 0; step < 3; ++step) {
    std::vector<lbm3d::ibm::PostCollisionCellValues> all(cells.size());
    std::vector<lbm3d::ibm::SurfelSample> one(directions.size());
    auto const physical = solver.MakePhysicalPopulationReader();
    sampler.Sample(physical, solver.RelaxationTime(), all);
    reference.Sample(physical, solver.RelaxationTime(), one);
    for (std::size_t cell = 0; cell < cells.size(); ++cell) {
      for (int q = 0; q < lbm3d::d3q19::ndir; ++q) {
        AMREX_ALWAYS_ASSERT(
            all[cell].populations[q] ==
            one[cell * lbm3d::d3q19::ndir + q].post_collision_population);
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
    CheckSampler(mesh, false);
    CheckSampler(mesh, true);
  }
  amrex::Finalize();
}
