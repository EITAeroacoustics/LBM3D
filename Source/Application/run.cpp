#include "RunRefinedPackage.H"
#include "RunSinglePackage.H"

#include <CasePackage.H>

#include <AMReX.H>
#include <AMReX_ParmParse.H>

#include <string>

int main(int argc, char* argv[]) {
  amrex::Initialize(argc, argv);
  {
    std::string directory;
    amrex::ParmParse package_pp("package");
    package_pp.get("path", directory);
    bool mapping_detail = false;
    package_pp.query("mapping_detail", mapping_detail);
    auto package = lbm3d::ReadCasePackage(directory);
    if (!package.refined_levels.empty()) {
      lbm3d::RunRefinedPackage(directory, package, mapping_detail);
    } else {
      lbm3d::RunSinglePackage(directory, package, mapping_detail);
    }
  }
  amrex::Finalize();
  return 0;
}
