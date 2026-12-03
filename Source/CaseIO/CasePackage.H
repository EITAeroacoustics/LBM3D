#ifndef LBM3D_CASE_PACKAGE_H_
#define LBM3D_CASE_PACKAGE_H_

#include <CaseData.H>

#include "SurfelPackage.H"

#include <AMReX_BoxArray.H>
#include <AMReX_DistributionMapping.H>
#include <AMReX_Geometry.H>
#include <AMReX_MultiFab.H>
#include <AMReX_Vector.H>

#include <array>
#include <optional>
#include <string>

namespace lbm3d {

// Write four FP64 macro components (rho, ux, uy, uz) in VisMF after validating
// the complete field. Grid boxes are fixed; MPI ownership may change at read
// time.
void WriteCasePackage(std::string const& directory, amrex::Geometry const& geom,
                      amrex::MultiFab const& macro_field,
                      BoundaryConditions const& boundary,
                      BodyForce const& uniform_body_force,
                      amrex::IntVect const& blocking_factor,
                      amrex::IntVect const& max_grid_size, bool save_mapping);

void WriteSurfelCasePackage(
    std::string const& directory, amrex::Geometry const& geom,
    amrex::MultiFab const& macro_field, BoundaryConditions const& boundary,
    BodyForce const& uniform_body_force, amrex::IntVect const& blocking_factor,
    amrex::IntVect const& max_grid_size, bool save_mapping,
    std::vector<SurfelBoxData> const& local_surfels);

// The fine initial field covers exactly refine(coarse_region, 2). Each level
// is written as a separate VisMF so ranks can read only their assigned boxes.
void WriteRefinedCasePackage(
    std::string const& directory, amrex::Geometry const& coarse_geometry,
    amrex::MultiFab const& coarse_macros, amrex::MultiFab const& fine_macros,
    amrex::Box const& coarse_region, BoundaryConditions const& boundary,
    BodyForce const& uniform_body_force, amrex::IntVect const& blocking_factor,
    amrex::IntVect const& max_grid_size, bool save_mapping);

struct RefinedLevelPackage {
  int ratio = 2;
  amrex::Box coarse_region;
  amrex::BoxArray boxes;
  amrex::Vector<int> recommended_mapping;
};

struct LoadedCasePackage {
  std::string version;
  bool has_surfels = false;
  BoundaryConditions boundary;
  BodyForce uniform_body_force;
  std::string units;
  amrex::BoxArray boxes;
  std::array<amrex::Real, 3> prob_lo;
  std::array<amrex::Real, 3> prob_hi;
  amrex::IntVect blocking_factor;
  amrex::IntVect max_grid_size;
  amrex::Vector<int> recommended_mapping;
  amrex::Vector<std::string> recommended_rank_signatures;
  std::optional<RefinedLevelPackage> fine_level;
};

LoadedCasePackage ReadCasePackage(std::string const& directory);
amrex::Geometry CaseGeometry(LoadedCasePackage const& package);
amrex::Geometry FineCaseGeometry(LoadedCasePackage const& package);
amrex::DistributionMapping SelectCaseMapping(LoadedCasePackage const& package,
                                             bool report_details = false);
amrex::DistributionMapping SelectFineMapping(LoadedCasePackage const& package,
                                             bool report_details = false);
void ReadInitialMacros(std::string const& directory,
                       amrex::MultiFab& macro_field);
void ReadFineInitialMacros(std::string const& directory,
                           amrex::MultiFab& macro_field);

} // namespace lbm3d

#endif
