#include <AMReX.H>

#include <LBM3D.H>
#include <GridLayout.H>
#include <InitialStateWriter.H>

#include <cmath>
#include <utility>

int main(int argc, char* argv[]) {
  amrex::Initialize(argc, argv);
  {
    lbm3d::CaseDefinition case_definition;
    case_definition.initial_condition = [](lbm3d::InitialStateWriter& writer) {
      writer.Fill([] AMREX_GPU_DEVICE(int, int, int) noexcept {
        return lbm3d::Moments{1.0, 0.0, 0.0, 0.0};
      });
    };
    amrex::Box domain(amrex::IntVect(0), amrex::IntVect(15));
    amrex::RealBox bounds(0.0, 0.0, 0.0, 32.0, 32.0, 32.0);
    amrex::Array<int, 3> periodic{1, 1, 1};
    amrex::Geometry geometry(domain, bounds, 0, periodic);
    // One box leaves extra MPI ranks without local cells.
    amrex::BoxArray boxes(domain);
    lbm3d::GridLayout layout{boxes, amrex::DistributionMapping(boxes)};
    lbm3d::LBM3D level(0.06, {}, std::move(case_definition), geometry,
                       std::move(layout));
    level.InitData();
    for (int step = 1; step <= 2; ++step) {
      level.AdvanceOneStep();
      amrex::Real const mass = level.TotalMass();
      AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
          level.Step() == step && std::abs(mass - 32768.0) < 1.e-9,
          "Standalone kernel failed to preserve the periodic rest state.");
    }
  }
  amrex::Finalize();
}
