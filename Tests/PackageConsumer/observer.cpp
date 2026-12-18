#include "VelocityObserver.H"

#include <SingleLevelDriver.H>
#include <GridLayout.H>
#include <InitialStateWriter.H>

#include <AMReX.H>
#include <AMReX_ParallelDescriptor.H>

#include <cmath>
#include <utility>

int main(int argc, char* argv[]) {
  amrex::Initialize(argc, argv);
  {
    lbm3d::CaseDefinition definition;
    definition.initial_condition = [](lbm3d::InitialStateWriter& writer) {
      writer.Fill([] AMREX_GPU_DEVICE(int, int, int) noexcept {
        return lbm3d::Moments{1.0, 0.02, -0.01, 0.005};
      });
    };
    lbm3d::SolverParameters parameters{0.06};
    parameters.max_step = 2;
    amrex::Box const domain(amrex::IntVect(0), amrex::IntVect(7));
    amrex::RealBox const bounds(0.0, 0.0, 0.0, 8.0, 8.0, 8.0);
    amrex::Array<int, 3> const periodic{1, 1, 1};
    amrex::Geometry const geometry(domain, bounds, 0, periodic);
    // One box leaves additional ranks empty. Sample a corner to exercise
    // incoming links across periodic faces on the odd AA step.
    amrex::BoxArray boxes(domain);
    lbm3d::GridLayout layout{boxes, amrex::DistributionMapping(boxes)};
    lbm3d::SingleLevelDriver driver(parameters, {}, std::move(definition),
                                    geometry, std::move(layout));
    lbm3d::test::VelocityObserver sample(0, amrex::IntVect(0));
    lbm3d::StepObserver& observer = sample;
    lbm3d::StepObserver::Levels const levels{&driver.Solver()};
    int expected_step = 0;
    auto check = [&] {
      AMREX_ALWAYS_ASSERT(driver.Solver().Step() == expected_step);
      ++expected_step;
      if (amrex::ParallelDescriptor::IOProcessor()) {
        auto const& velocity = sample.RootVelocity();
        AMREX_ALWAYS_ASSERT(std::abs(velocity[0] - 0.02) < 1.e-8 &&
                            std::abs(velocity[1] + 0.01) < 1.e-8 &&
                            std::abs(velocity[2] - 0.005) < 1.e-8);
      }
    };
    driver.Run(
        [&](lbm3d::LBM3D const&) {
          observer.AfterStep(levels);
          check();
        },
        nullptr,
        [&](lbm3d::LBM3D const&) {
          observer.Initialize(levels);
          check();
        });
    observer.Finish(levels);
    AMREX_ALWAYS_ASSERT(expected_step == 3);
  }
  amrex::Finalize();
}
