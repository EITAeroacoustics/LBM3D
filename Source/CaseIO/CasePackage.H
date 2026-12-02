#ifndef LBM3D_CASE_PACKAGE_H_
#define LBM3D_CASE_PACKAGE_H_

#include <CaseDefinition.H>
#include <GridLayout.H>

#include <AMReX_Geometry.H>
#include <AMReX_MultiFab.H>

#include <string>

namespace lbm3d {

// The file stores four FP64 macro components (rho, ux, uy, uz) in VisMF.
// Grid boxes are fixed by the case; MPI ownership may change at read time.
void WriteCasePackage(std::string const& directory, amrex::Geometry const& geom,
                      amrex::MultiFab const& macro_field,
                      CaseDefinition const& case_definition, amrex::Real nu,
                      amrex::IntVect const& blocking_factor,
                      amrex::IntVect const& max_grid_size, bool save_mapping);

struct LoadedCasePackage {
  CaseDefinition definition;
  GridLayout layout;
  amrex::Real nu;
};

LoadedCasePackage ReadCasePackage(std::string const& directory);

} // namespace lbm3d

#endif
