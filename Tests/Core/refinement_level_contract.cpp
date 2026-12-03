#include <CasePackage.H>
#include <InitialStateWriter.H>
#include <LBM3D.H>
#include <CoarseFineBoundary.H>

#include <AMReX.H>
#include <AMReX_Arena.H>
#include <AMReX_ParReduce.H>
#include <AMReX_ParallelDescriptor.H>
#include <AMReX_ParmParse.H>
#include <AMReX_Print.H>

#include <cmath>
#include <memory>
#include <string>
#include <utility>

namespace {

lbm3d::CaseDefinition
MakeCaseDefinition(lbm3d::LoadedCasePackage const& package,
                   std::shared_ptr<amrex::MultiFab> initial_macros) {
  lbm3d::CaseDefinition definition;
  definition.boundary = package.boundary;
  definition.uniform_body_force = package.uniform_body_force;
  definition.initial_condition = [initial_macros = std::move(initial_macros)](
                                     lbm3d::InitialStateWriter& writer) {
    writer.FillFromMacroField(*initial_macros);
  };
  return definition;
}

amrex::Real CompositeMass(lbm3d::LBM3D const& coarse, lbm3d::LBM3D const& fine,
                          amrex::Box const& coarse_region) {
  auto const& state = coarse.DistributionState();
  auto const arrays = state.const_arrays();
  auto const reader = coarse.MakePhysicalPopulationReader();
  amrex::Real covered_mass = amrex::ParReduce(
      amrex::TypeList<amrex::ReduceOpSum>{}, amrex::TypeList<amrex::Real>{},
      state, amrex::IntVect(0),
      [=] AMREX_GPU_DEVICE(int box, int i, int j,
                           int k) noexcept -> amrex::GpuTuple<amrex::Real> {
        if (!coarse_region.contains(amrex::IntVect(AMREX_D_DECL(i, j, k)))) {
          return {0.0};
        }
        amrex::Real values[lbm3d::d3q19::ndir];
        reader.ReadCell(arrays[box], i, j, k, values);
        amrex::Real mass = 0.0;
        for (int q = 0; q < lbm3d::d3q19::ndir; ++q) {
          mass += values[q];
        }
        return {mass};
      });
  amrex::ParallelDescriptor::ReduceRealSum(covered_mass);
  return coarse.TotalMass() - covered_mass + fine.TotalMass() / 8.0;
}

} // namespace

int main(int argc, char* argv[]) {
  amrex::Initialize(argc, argv);
  {
    std::string directory;
    amrex::ParmParse("package").get("path", directory);
    auto const package = lbm3d::ReadCasePackage(directory);
    AMREX_ALWAYS_ASSERT(package.fine_level.has_value());
    bool uniform = true;
    amrex::ParmParse("test").query("uniform", uniform);
    int steps = 10;
    amrex::ParmParse("test").query("steps", steps);
    lbm3d::GridLayout coarse_layout{package.boxes,
                                    lbm3d::SelectCaseMapping(package)};
    lbm3d::GridLayout fine_layout{package.fine_level->boxes,
                                  lbm3d::SelectFineMapping(package), false};
    auto coarse_macros = std::make_shared<amrex::MultiFab>(
        coarse_layout.boxes, coarse_layout.mapping, 4, 0,
        amrex::MFInfo().SetArena(amrex::The_Cpu_Arena()));
    auto fine_macros = std::make_shared<amrex::MultiFab>(
        fine_layout.boxes, fine_layout.mapping, 4, 0,
        amrex::MFInfo().SetArena(amrex::The_Cpu_Arena()));
    lbm3d::ReadInitialMacros(directory, *coarse_macros);
    lbm3d::ReadFineInitialMacros(directory, *fine_macros);
    amrex::AmrInfo mesh_info;
    mesh_info.blocking_factor = {package.blocking_factor};
    mesh_info.max_grid_size = {package.max_grid_size};
    lbm3d::LBM3D coarse(0.06, MakeCaseDefinition(package, coarse_macros),
                        lbm3d::CaseGeometry(package), mesh_info, coarse_layout);
    lbm3d::LBM3D fine(0.06, MakeCaseDefinition(package, fine_macros),
                      lbm3d::FineCaseGeometry(package), mesh_info, fine_layout);
    coarse.InitData();
    fine.InitData();
    amrex::Real const coarse_mass = coarse.TotalMass();
    amrex::Real const fine_mass = fine.TotalMass();
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
        fine.TimeStep() == coarse.TimeStep() / 2.0 &&
            std::abs((fine.RelaxationTime() - 0.5) /
                         (coarse.RelaxationTime() - 0.5) -
                     2.0) < 1.e-13,
        "Independent coarse and fine AA level initialization failed.");
    if (uniform) {
      AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
          std::abs(coarse_mass / (1.125 * package.boxes.numPts()) - 1.0) <
                  1.e-7 &&
              std::abs(fine_mass /
                           (1.125 * package.fine_level->boxes.numPts()) -
                       1.0) < 1.e-7,
          "Uniform coarse and fine fields did not initialize correctly.");
    }
    lbm3d::CoarseFineBoundary interface(coarse, fine,
                                        package.fine_level->coarse_region);
    amrex::Real const composite_initial =
        CompositeMass(coarse, fine, package.fine_level->coarse_region);
    for (int coarse_step = 0; coarse_step < steps; ++coarse_step) {
      interface.SaveCoarseOld();
      coarse.AdvanceOneStep();
      interface.SaveCoarseNew();
      fine.AdvanceOneStep();
      interface.FillFineHalfStep();
      fine.AdvanceOneStep();
      interface.FillFineFullStep();
      interface.RestrictFineToCoarse();
    }
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
        coarse.Time() == fine.Time() && coarse.Step() == steps &&
            fine.Step() == 2 * steps &&
            (!uniform || std::abs(fine.TotalMass() / fine_mass - 1.0) < 1.e-7),
        "Fixed two-level AA subcycling failed the uniform-flow check.");
    amrex::Real const composite_final =
        CompositeMass(coarse, fine, package.fine_level->coarse_region);
    amrex::Print() << (uniform ? "REFINEMENT_LEVEL_PASS ranks="
                               : "REFINEMENT_LEVEL_DIAGNOSTIC ranks=")
                   << amrex::ParallelDescriptor::NProcs()
                   << " coarse_dt=" << coarse.TimeStep()
                   << " fine_dt=" << fine.TimeStep()
                   << " coarse_mass=" << coarse_mass
                   << " fine_mass=" << fine_mass << " composite_mass_drift="
                   << (composite_final - composite_initial) / composite_initial
                   << '\n';
  }
  amrex::Finalize();
  return 0;
}
