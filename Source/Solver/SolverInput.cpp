#include "SolverInput.H"

#include <AMReX_ParmParse.H>

namespace lbm3d {

SolverParameters ReadSolverParameters() {
  SolverParameters parameters;
  amrex::ParmParse("physics").get("nu", parameters.nu);
  return parameters;
}

} // namespace lbm3d
