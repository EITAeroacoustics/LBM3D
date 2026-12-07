#ifndef LBM3D_CASE_PACKAGE_H_
#define LBM3D_CASE_PACKAGE_H_

#include <CaseData.H>
#include <ReflectedTransportData.H>
#include <SurfelData.H>

#include <AMReX_BoxArray.H>
#include <AMReX_DistributionMapping.H>
#include <AMReX_Geometry.H>
#include <AMReX_MultiFab.H>
#include <AMReX_Vector.H>

#include <array>
#include <string>
#include <vector>

namespace lbm3d {

struct RefinedLevelPackage {
  int ratio = 2;
  amrex::Box coarse_region;
  amrex::BoxArray boxes;
  amrex::Vector<int> recommended_mapping;
};

struct LoadedCasePackage {
  std::string version;
  bool has_surfels = false;
  bool has_reflected_transport = false;
  // The package contains per-level fluid volume and centroid records.
  bool has_fluid_volume_records = false;
  int surfel_level = -1;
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
  std::vector<RefinedLevelPackage> refined_levels;
};

LoadedCasePackage ReadCasePackage(std::string const& directory);
int LevelCount(LoadedCasePackage const& package);
amrex::BoxArray const& LevelBoxes(LoadedCasePackage const& package, int level);
amrex::Geometry LevelGeometry(LoadedCasePackage const& package, int level);
amrex::DistributionMapping SelectLevelMapping(LoadedCasePackage const& package,
                                              int level,
                                              bool report_details = false);
void ReadLevelInitialMacros(std::string const& directory, int level,
                            amrex::MultiFab& macro_field);
// Available while a refined package is being written, before Complete exists.
std::vector<SurfelFluidCellData>
ReadRefinedSurfelFluidCells(std::string const& directory, int level,
                            int box_id);
std::vector<SurfelBoxData>
ReadRefinedSurfelBoxes(std::string const& directory,
                       LoadedCasePackage const& package,
                       amrex::DistributionMapping const& finest_mapping);
std::vector<SurfelBoxData>
ReadRefinedFluidBoxes(std::string const& directory,
                      LoadedCasePackage const& package, int level,
                      amrex::DistributionMapping const& mapping);
std::vector<case_io::ReflectedTransportBoxData>
ReadRefinedTransportBoxes(std::string const& directory,
                          LoadedCasePackage const& package,
                          amrex::DistributionMapping const& finest_mapping);

// Single-level entry points retained for V4/V6/V7/V8 packages.
amrex::Geometry CaseGeometry(LoadedCasePackage const& package);
amrex::DistributionMapping SelectCaseMapping(LoadedCasePackage const& package,
                                             bool report_details = false);
void ReadInitialMacros(std::string const& directory,
                       amrex::MultiFab& macro_field);

} // namespace lbm3d

#endif
