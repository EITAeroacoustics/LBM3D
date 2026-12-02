#include "CasePackage.H"

#include <Driver.H>
#include <SolverInput.H>

#include <AMReX.H>
#include <AMReX_ParmParse.H>
#include <AMReX_Print.H>

#include <string>
#include <utility>

int main(int argc, char* argv[]) {
  amrex::Initialize(argc, argv);
  {
    std::string directory;
    amrex::ParmParse("package").get("path", directory);
    auto package = lbm3d::ReadCasePackage(directory);
    auto parameters = lbm3d::ReadSolverParameters();
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
        parameters.nu == package.nu,
        "physics.nu must match the case package viscosity.");
    lbm3d::Driver driver(parameters, std::move(package.definition),
                         std::move(package.layout));
    driver.Run();
    amrex::Print() << "CASE PACKAGE completed step=" << driver.Solver().Step()
                   << " time=" << driver.Solver().Time() << '\n';
  }
  amrex::Finalize();
  return 0;
}
