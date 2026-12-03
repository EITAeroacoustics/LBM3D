#include <CasePackage.H>
#include <InitialStateWriter.H>
#include <LBM3D.H>

#include "RefinementFieldStream.H"
#include "RefinementPerturbation.H"

#include <AMReX.H>
#include <AMReX_Arena.H>
#include <AMReX_Gpu.H>
#include <AMReX_ParallelDescriptor.H>
#include <AMReX_ParmParse.H>
#include <AMReX_Print.H>

#include <memory>
#include <iomanip>
#include <string>
#include <utility>

int main(int argc, char* argv[]) {
  amrex::Initialize(argc, argv);
  {
    std::string directory;
    amrex::ParmParse("package").get("path", directory);
    auto const package = lbm3d::ReadCasePackage(directory);
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
        package.refined_levels.empty(),
        "Full-fine reference requires a single-level case.");
    int steps = 0;
    amrex::ParmParse("test").get("steps", steps);
    AMREX_ALWAYS_ASSERT(steps >= 0);
    bool measure_timing = false;
    amrex::ParmParse("test").query("measure_timing", measure_timing);
    int timing_refinement_factor = 2;
    amrex::ParmParse("test").query("timing_refinement_factor",
                                   timing_refinement_factor);
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
        !measure_timing || (timing_refinement_factor >= 1 &&
                            steps == 60 * timing_refinement_factor),
        "Full-fine timing requires 10 warmup and 50 measured coarse-equivalent "
        "steps at test.timing_refinement_factor fine steps per coarse step.");
    amrex::Real nu = 0.06;
    amrex::ParmParse("physics").query("nu", nu);
    lbm3d::GridLayout layout{package.boxes, lbm3d::SelectCaseMapping(package)};
    auto initial_macros = std::make_shared<amrex::MultiFab>(
        layout.boxes, layout.mapping, 4, 0,
        amrex::MFInfo().SetArena(amrex::The_Cpu_Arena()));
    lbm3d::ReadInitialMacros(directory, *initial_macros);
    std::string perturbation = "none";
    amrex::ParmParse("test").query("perturbation", perturbation);
    if (perturbation != "none") {
      auto const geometry = lbm3d::CaseGeometry(package);
      int coarse_width = geometry.Domain().length(0) / 2;
      amrex::ParmParse("test").query("reference_coarse_width", coarse_width);
      AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
          coarse_width > 0, "test.reference_coarse_width must be positive.");
      int lower = coarse_width / 4;
      int upper = 3 * coarse_width / 4 - 1;
      amrex::ParmParse("test").query("reference_region_lo", lower);
      amrex::ParmParse("test").query("reference_region_hi", upper);
      AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
          lower >= 0 && upper >= lower && upper < coarse_width,
          "Reference interface region must lie in its parent grid.");
      amrex::Box const coarse_region(
          amrex::IntVect(AMREX_D_DECL(lower, lower, lower)),
          amrex::IntVect(AMREX_D_DECL(upper, upper, upper)));
      lbm3d::test::AddInterfacePerturbation(
          *initial_macros, geometry, coarse_region,
          (geometry.ProbHi(0) - geometry.ProbLo(0)) / coarse_width,
          perturbation);
    }
    lbm3d::CaseDefinition definition;
    definition.boundary = package.boundary;
    definition.uniform_body_force = package.uniform_body_force;
    definition.initial_condition = [initial_macros = std::move(initial_macros)](
                                       lbm3d::InitialStateWriter& writer) {
      writer.FillFromMacroField(*initial_macros);
    };
    amrex::AmrInfo mesh_info;
    mesh_info.blocking_factor = {package.blocking_factor};
    mesh_info.max_grid_size = {package.max_grid_size};
    lbm3d::LBM3D solver(nu, std::move(definition), lbm3d::CaseGeometry(package),
                        mesh_info, layout);
    solver.InitData();
    amrex::Real timing_start = 0.0;
    amrex::Real measured_seconds = 0.0;
    for (int step = 0; step < steps; ++step) {
      solver.AdvanceOneStep();
      if (measure_timing && step == 10 * timing_refinement_factor - 1) {
        amrex::Gpu::streamSynchronizeAll();
        timing_start = amrex::second();
      } else if (measure_timing && step == steps - 1) {
        amrex::Gpu::streamSynchronizeAll();
        measured_seconds = amrex::second() - timing_start;
      }
    }
    if (measure_timing) {
      amrex::ParallelDescriptor::ReduceRealMax(measured_seconds);
      amrex::Print() << std::setprecision(17)
                     << "FULL_FINE_TIMING factor=" << timing_refinement_factor
                     << " warmup_coarse=10 measured_coarse=50 "
                     << "seconds=" << measured_seconds
                     << " seconds_per_coarse_equivalent="
                     << measured_seconds / 50.0 << '\n';
    } else {
      lbm3d::test::StreamMacroscopicFields(solver);
    }
    amrex::Print() << "FULL_FINE_REFERENCE_PASS steps=" << steps
                   << " time=" << solver.Time() << '\n';
  }
  amrex::Finalize();
}
