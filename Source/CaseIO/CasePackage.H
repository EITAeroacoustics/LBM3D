#ifndef LBM3D_CASE_PACKAGE_H_
#define LBM3D_CASE_PACKAGE_H_

#include <BodyForce.H>
#include <BodyRegion.H>
#include <BoundaryConditions.H>
#include <SpongeLayout.H>

#include <AMReX_BoxArray.H>
#include <AMReX_Geometry.H>

#include <array>
#include <string>
#include <vector>

namespace amrex {
class MultiFab;
}

namespace lbm3d {

struct RefinedLevelPackage {
  int ratio = 2;
  amrex::Box coarse_region;
  amrex::BoxArray boxes;
};

struct LoadedCasePackage {
  std::string version;
  bool has_surfels = false;
  int eb_subdivisions = 0;
  std::vector<BodyRegion> bodies;
  int surfel_level = -1;
  BoundaryConditions boundary;
  BodyForce uniform_body_force;
  SpongeLayout sponge_layout;
  std::string units;
  amrex::BoxArray boxes;
  std::array<amrex::Real, 3> prob_lo;
  std::array<amrex::Real, 3> prob_hi;
  amrex::IntVect blocking_factor;
  amrex::IntVect max_grid_size;
  std::vector<RefinedLevelPackage> refined_levels;
};

LoadedCasePackage ReadCasePackage(std::string const& directory);
int LevelCount(LoadedCasePackage const& package);
amrex::BoxArray const& LevelBoxes(LoadedCasePackage const& package, int level);
amrex::Geometry LevelGeometry(LoadedCasePackage const& package, int level);
void ReadLevelInitialMacros(std::string const& directory, int level,
                            amrex::MultiFab& macro_field);
// Single-level entry points for supported case-package versions.
amrex::Geometry CaseGeometry(LoadedCasePackage const& package);
void ReadInitialMacros(std::string const& directory,
                       amrex::MultiFab& macro_field);

} // namespace lbm3d

#endif
