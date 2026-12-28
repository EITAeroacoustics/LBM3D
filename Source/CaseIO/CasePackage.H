#ifndef LBM3D_CASE_PACKAGE_H_
#define LBM3D_CASE_PACKAGE_H_

#include "CaseRegion.H"
#include <BodyForce.H>
#include <BodyRegion.H>
#include <BoundaryConditions.H>
#include <SpongeLayout.H>

#include <AMReX_BoxArray.H>
#include <AMReX_Geometry.H>

#include <array>
#include <cstdint>
#include <memory>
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

struct LoadedCasePackage;

// A small, copyable reference to an immutable published package. Delayed
// initializers retain this reference, never the Header or the whole hierarchy.
class CaseFiles {
public:
  void ReadLevelInitialMacros(int level, amrex::MultiFab& field) const;
  std::unique_ptr<amrex::MultiFab>
  ReadSpongeStrength(SpongeLayout const& layout,
                     amrex::DistributionMapping const& mapping) const;
  std::uint64_t StaticIdentity() const { return static_identity; }

private:
  friend struct LoadedCasePackage;
  friend struct CaseInput;
  std::string directory;
  bool vismf = false;
  std::uint64_t static_identity = 0;
};

struct LoadedCasePackage {
  std::string version;
  bool has_surfels = false;
  bool has_native_support = false;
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
  // V24 contains fixed bodies only. Never infer motion from a body name.
  std::vector<CaseRegion> regions;
  // Verified archive identities, independent of directory and MPI partition.
  std::string facet_identity, support_identity;
  // Only the owner of a body-frame hierarchy may explicitly bind it.
  // Ordinary fixed cases never acquire a motion from a surface name.
  void BindHierarchyRegion(CaseRegion const& region);
  int hierarchy_region = 0;

  CaseFiles files;
  CaseFiles const& FilesFor(std::string const& directory) const;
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
