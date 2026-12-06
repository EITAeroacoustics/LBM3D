#include "TestMesh.H"
#include <PhysicalPopulations.H>

#include <AMReX.H>
#include <AMReX_ParmParse.H>

#include <Driver.H>
#include <InitialStateWriter.H>
#include <SolverInput.H>

#include <string>
#include <limits>
#include <utility>

namespace {

struct RestState {
  amrex::Real rho;
  amrex::Real ux;
  amrex::Real uy;
  amrex::Real uz;
};

} // namespace

int main(int argc, char* argv[]) {
  amrex::Initialize(argc, argv);
  {
    std::string mode;
    amrex::ParmParse("test").get("mode", mode);
    auto mesh = ReadTestMesh();
    lbm3d::CaseDefinition case_definition;
    if (mode != "missing_initial_condition") {
      case_definition.initial_condition =
          [mode](lbm3d::InitialStateWriter& writer) {
            if (mode == "fill_missing") {
              return;
            }
            RestState initial{1.0, 0.0, 0.0, 0.0};
            if (mode == "zero_density") {
              initial.rho = 0.0;
            }
            if (mode == "nonfinite_velocity") {
              initial.ux = std::numeric_limits<amrex::Real>::quiet_NaN();
            }
            auto const rest = [initial] AMREX_GPU_DEVICE(
                                  int, int, int) noexcept { return initial; };
            writer.Fill(rest);
            if (mode == "fill_twice") {
              writer.Fill(rest);
            }
          };
    }

    if (mode == "advance_before_init" || mode == "reader_before_init" ||
        mode == "distribution_before_init") {
      lbm3d::LBM3D solver(lbm3d::ReadSolverParameters().nu,
                          std::move(case_definition), mesh.geometry, mesh.info);
      if (mode == "advance_before_init") {
        solver.AdvanceOneStep();
      } else if (mode == "reader_before_init") {
        (void)solver.MakePhysicalPopulationReader();
      } else {
        (void)solver.DistributionState();
      }
    } else {
      lbm3d::Driver driver(lbm3d::ReadSolverParameters(),
                           std::move(case_definition), mesh.geometry,
                           mesh.info);
      driver.Run();
      if (mode == "run_twice") {
        driver.Run();
      } else if (mode == "stop_after_threshold") {
        AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
            driver.Solver().Step() == 2,
            "stop_time must be reached by a completed step.");
      } else if (mode == "wall_limit_only") {
        AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
            driver.Solver().Step() == 1,
            "A positive wall limit must stop after the first completed step.");
      }
    }
  }
  amrex::Finalize();
}
