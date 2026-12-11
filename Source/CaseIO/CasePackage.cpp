#include "CasePackage.H"
#include "CasePackagePrivate.H"
#include "MemoryInputBuffer.H"
#include "ReflectedTransportPackage.H"
#include "SurfelPackage.H"

#include <BoundaryGridValidation.H>
#include <FixedLevelGeometry.H>
#include <SpongeData.H>

#include <AMReX_ParallelDescriptor.H>
#include <AMReX_MultiFab.H>
#include <AMReX_VisMF.H>

#include <istream>
#include <vector>

using namespace amrex;

namespace lbm3d {

using namespace case_io::detail;

LoadedCasePackage ReadCasePackage(std::string const& directory) {
  std::string marker;
  {
    Vector<char> bytes;
    ParallelDescriptor::ReadAndBcastFile(directory + "/Complete", bytes);
    case_io::MemoryInputBuffer input_buffer(bytes.data(), bytes.size() - 1);
    std::istream input(&input_buffer);
    input >> marker;
    std::string extra;
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
        !(input >> extra), "Case package Complete has extra records.");
  }
  bool const supported_marker =
      marker == case_version_v4 || marker == case_version_v7 ||
      marker == case_version_v9 || marker == case_version_v10 ||
      marker == case_version_v13 || marker == case_version_v15 ||
      marker == case_version_v17;
  AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
      supported_marker,
      "Case package Complete is empty or has an unsupported version: " +
          directory + "/Complete; regenerate the package.");
  Vector<char> buffer;
  ParallelDescriptor::ReadAndBcastFile(directory + "/Header", buffer);
  case_io::MemoryInputBuffer header_buffer(buffer.data(), buffer.size() - 1);
  std::istream input(&header_buffer);
  std::string version;
  input >> version;
  AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
      version == marker,
      "Case package Header version is missing or differs from Complete: " +
          directory + "/Header; regenerate the package.");
  bool const has_precomputed_sponge = version == case_version_v17;
  bool sparse_layout = IsSparseVersion(version) && !has_precomputed_sponge;
  bool const has_open_boundary_fields =
      version == case_version_v7 || version == case_version_v9 ||
      version == case_version_v10 || has_precomputed_sponge || sparse_layout;
  bool const has_reserved_sponge_widths =
      version == case_version_v9 || version == case_version_v10 ||
      sparse_layout || has_precomputed_sponge;
  bool has_refined_levels = version == case_version_v10 || sparse_layout;
  LoadedCasePackage package;
  SpongeDefinition sponge;
  package.version = version;
  input >> package.units;
  AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
      package.units == "dimensionless",
      "Case package requires dimensionless units.");
  auto const boundary_code_valid = [&](int code) {
    switch (static_cast<BoundaryCondition>(code)) {
    case BoundaryCondition::Periodic:
    case BoundaryCondition::NoSlipWall:
    case BoundaryCondition::Symmetry:
      return true;
    case BoundaryCondition::VelocityInlet:
    case BoundaryCondition::DensityOutlet:
      return has_open_boundary_fields;
    case BoundaryCondition::FarField:
      return version == case_version_v9 || version == case_version_v15 ||
             has_precomputed_sponge;
    }
    return false;
  };
  for (int d = 0; d < 3; ++d) {
    int lo = 0;
    int hi = 0;
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
        static_cast<bool>(input >> lo >> hi),
        "Case package Header is missing boundary conditions.");
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
        boundary_code_valid(lo) && boundary_code_valid(hi),
        "Case package has an unsupported boundary type.");
    package.boundary.lo[d] = static_cast<BoundaryCondition>(lo);
    package.boundary.hi[d] = static_cast<BoundaryCondition>(hi);
  }
  input >> package.uniform_body_force.x >> package.uniform_body_force.y >>
      package.uniform_body_force.z;
  if (has_open_boundary_fields) {
    input >> package.has_surfels >> package.boundary.reference_velocity[0] >>
        package.boundary.reference_velocity[1] >>
        package.boundary.reference_velocity[2] >>
        package.boundary.reference_density;
    if (has_reserved_sponge_widths) {
      int reserved_inlet_width = 0;
      int reserved_outlet_width = 0;
      input >> reserved_inlet_width;
      if (version == case_version_v15 || has_precomputed_sponge) {
        input >> reserved_outlet_width;
      }
      AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
          !input.fail() && reserved_inlet_width == 0 &&
              reserved_outlet_width == 0,
          "Legacy sponge widths are unsupported; regenerate a V17 sponge "
          "case package.");
    }
  }
  AMREX_ALWAYS_ASSERT_WITH_MESSAGE(!input.fail(),
                                   "Case package Header is incomplete.");
  AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
      BoundaryConfigurationValid(package.boundary),
      "Case package has an unsupported boundary face pairing or an "
      "x inlet/outlet with no-slip side faces; regenerate the package.");
  bool const has_open_boundary = HasOpenBoundary(package.boundary);
  if (has_open_boundary) {
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
        OpenBoundaryValuesValid(package.boundary),
        "Case package open-boundary reference velocity and density must "
        "be finite, with |u|<0.3 and rho>0.");
  }
  AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
      BodyForceFinite(package.uniform_body_force) &&
          (!has_open_boundary || BodyForceZero(package.uniform_body_force)),
      "Case package body force must be finite; open boundaries require "
      "zero force. Regenerate the package.");
  if (has_precomputed_sponge) {
    int refined = 0;
    int region_count = 0;
    input >> refined >> region_count;
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
        !input.fail() && (refined == 0 || refined == 1) && region_count > 0 &&
            region_count <= 6,
        "V17 sponge Header requires a refinement flag and one to six regions.");
    has_refined_levels = refined == 1;
    sparse_layout = package.has_surfels;
    sponge.regions.resize(region_count);
    for (SpongeRegion& region : sponge.regions) {
      input >> region.cells >> region.normal_axis >> region.upper_side >>
          region.maximum_strength;
    }
  }
  AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
      has_refined_levels || !package.has_surfels,
      "Single-level Surfel packages are unsupported; regenerate with a "
      "refined transport plan.");
  for (int d = 0; d < 3; ++d) {
    input >> package.prob_lo[d] >> package.prob_hi[d];
  }
  for (int d = 0; d < 3; ++d) {
    input >> package.blocking_factor[d] >> package.max_grid_size[d];
  }
  package.boxes.readFrom(input);
  AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
      !package.boxes.empty() && package.boxes.isDisjoint() &&
          package.boxes.numPts() == package.boxes.minimalBox().numPts(),
      "Case package base boxes must cover their complete domain.");
  AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
      BoundaryDomainValid(package.boundary, package.boxes.minimalBox()),
      "Case package x inlet/outlet needs three cells; y/z far-field "
      "needs two distinct boundary cells. Regenerate the package.");
  AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
      BoundaryLayoutValid(package.boundary, package.boxes.minimalBox(),
                          package.boxes),
      "Case package x inlet/outlet has a one-cell-thick boundary box; "
      "regenerate with larger blocking_factor or max_grid_size.");
  if (has_precomputed_sponge) {
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
        SpongeDefinitionValid(sponge, package.boxes.minimalBox()) &&
            SpongeFacesMatchBoundary(sponge, package.boundary),
        "V17 sponge regions need valid open boundary faces.");
    package.sponge_layout = BuildSpongeLayout(package.boxes, sponge);
  }
  int reserved_rank_count = -1;
  AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
      static_cast<bool>(input >> reserved_rank_count) &&
          reserved_rank_count == 0,
      "Case package contains a saved rank mapping; regenerate it without "
      "rank ownership.");
  if (has_refined_levels) {
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
        package.has_surfels == sparse_layout,
        "Refined packages must pair Surfels with a sparse transport layout.");
    bool const periodic_x =
        package.boundary.lo[0] == BoundaryCondition::Periodic &&
        package.boundary.hi[0] == BoundaryCondition::Periodic;
    bool const open_x =
        package.boundary.lo[0] == BoundaryCondition::VelocityInlet &&
        package.boundary.hi[0] == BoundaryCondition::DensityOutlet;
    bool const supported_x =
        package.has_surfels ? periodic_x || open_x : periodic_x;
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
        supported_x,
        "Refined package without Surfels requires periodic x; with Surfels, "
        "use periodic x or x inlet/outlet.");
    bool valid_yz = true;
    for (int d = 1; d < 3; ++d) {
      bool const periodic =
          package.boundary.lo[d] == BoundaryCondition::Periodic &&
          package.boundary.hi[d] == BoundaryCondition::Periodic;
      bool const far_field =
          package.boundary.lo[d] == BoundaryCondition::FarField &&
          package.boundary.hi[d] == BoundaryCondition::FarField;
      bool const symmetry =
          package.boundary.lo[d] == BoundaryCondition::Symmetry &&
          package.boundary.hi[d] == BoundaryCondition::Symmetry;
      valid_yz &= periodic ||
                  ((version == case_version_v15 || has_precomputed_sponge) &&
                   far_field) ||
                  (package.has_surfels && symmetry);
    }
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
        valid_yz && BodyForceZero(package.uniform_body_force),
        "Refined package requires zero force and paired periodic, far-field "
        "or symmetry y/z faces.");
    int refined_count = 0;
    input >> refined_count;
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
        !input.fail() && refined_count > 0 && refined_count <= 16,
        "Refined case package requires 1 to 16 refined levels.");
    package.refined_levels.resize(refined_count);
    Box parent_region = package.boxes.minimalBox();
    BoxArray parent_boxes = package.boxes;
    for (auto& child : package.refined_levels) {
      input >> child.ratio;
      input >> child.coarse_region;
      child.boxes.readFrom(input);
      AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
          !input.fail() && child.ratio == 2,
          "Case package has an incomplete or unsupported refined level.");
      ValidateRefinedChildGeometry(child.coarse_region, child.boxes,
                                   parent_region, parent_boxes, sparse_layout);
      parent_region = child.boxes.minimalBox();
      parent_boxes = child.boxes;
    }
    // Fine boxes nest inside the first patch, and Surfel support is checked
    // against the finest valid boxes when its records are read. Separating
    // this L0 patch therefore separates every Surfel support cell.
    if (sparse_layout) {
      input >> package.surfel_level;
      AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
          !input.fail() && package.surfel_level == refined_count,
          "Refined Surfels must reside on the finest level.");
    }
    if (has_precomputed_sponge) {
      for (SpongeRegion const& region : sponge.regions) {
        AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
            !(amrex::grow(region.cells, 1) &
              package.refined_levels.front().coarse_region)
                 .ok(),
            "V17 sponge must stay one level-0 cell outside the first "
            "refined patch.");
      }
    }
    if (sparse_layout) {
      int reflected_transport = 0;
      input >> reflected_transport;
      AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
          !input.fail() && package.has_surfels && reflected_transport == 1,
          "Reflected packages require a complete finest-level transport plan.");
    }
  }

  std::string extra;
  AMREX_ALWAYS_ASSERT_WITH_MESSAGE(!(input >> extra),
                                   "Case package Header has extra records.");

  return package;
}

int LevelCount(LoadedCasePackage const& package) {
  return 1 + static_cast<int>(package.refined_levels.size());
}

BoxArray const& LevelBoxes(LoadedCasePackage const& package, int level) {
  AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
      level >= 0 && level < LevelCount(package),
      "Requested case level is outside the package level range.");
  return level == 0 ? package.boxes : package.refined_levels[level - 1].boxes;
}

Geometry LevelGeometry(LoadedCasePackage const& package, int level) {
  LevelBoxes(package, level);
  Box domain = package.boxes.minimalBox();
  Array<int, 3> periodic{};
  for (int d = 0; d < 3; ++d) {
    periodic[d] = package.boundary.lo[d] == BoundaryCondition::Periodic;
  }
  RealBox bounds(package.prob_lo, package.prob_hi);
  Geometry const base_geometry(domain, bounds, 0, periodic);
  return grid::MakeFixedLevelGeometry(base_geometry, level);
}

Geometry CaseGeometry(LoadedCasePackage const& package) {
  return LevelGeometry(package, 0);
}

void ReadLevelInitialMacros(std::string const& directory, int level,
                            MultiFab& macro_field) {
  AMREX_ALWAYS_ASSERT_WITH_MESSAGE(level >= 0,
                                   "Case level index must be nonnegative.");
  VisMF::Read(macro_field, directory + "/InitialMacros" +
                               (level == 0 ? "" : "_" + std::to_string(level)));
}

std::vector<SurfelFluidCellData>
ReadRefinedSurfelFluidCells(std::string const& directory, int level,
                            int box_id) {
  return ReadSurfelFluidCells(RefinedSurfelDirectory(directory, level), box_id);
}

std::vector<SurfelBoxData>
ReadRefinedSurfelBoxes(std::string const& directory,
                       LoadedCasePackage const& package,
                       DistributionMapping const& finest_mapping) {
  bool const sparse_layout = IsSparseVersion(package.version);
  AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
      sparse_layout && package.has_surfels &&
          package.surfel_level == LevelCount(package) - 1,
      "Refined Surfel read requires a finest-level Surfel case package.");
  auto const& boxes = LevelBoxes(package, package.surfel_level);
  auto local_surfels =
      ReadSurfelBoxes(RefinedSurfelDirectory(directory, package.surfel_level),
                      boxes, finest_mapping);
  ValidateLevelFluidBoxes(boxes, nullptr, local_surfels, true);
  ValidateFinestSurfelSupport(boxes, local_surfels);
  return local_surfels;
}

std::vector<SurfelBoxData>
ReadRefinedSurfelFacetBoxes(std::string const& directory,
                            LoadedCasePackage const& package,
                            DistributionMapping const& finest_mapping) {
  AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
      IsSparseVersion(package.version) && package.has_surfels &&
          package.surfel_level == LevelCount(package) - 1,
      "Surfel facet geometry requires a finest-level Surfel package.");
  return ReadSurfelFacetBoxes(
      RefinedSurfelDirectory(directory, package.surfel_level),
      LevelBoxes(package, package.surfel_level), finest_mapping);
}

std::vector<SurfelBoxData>
ReadRefinedFluidBoxes(std::string const& directory,
                      LoadedCasePackage const& package, int level,
                      DistributionMapping const& mapping) {
  AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
      IsSparseVersion(package.version) && package.has_surfels && level >= 0 &&
          level < LevelCount(package),
      "Multilevel fluid-volume records require a sparse Surfel package.");
  auto const& boxes = LevelBoxes(package, level);
  auto local_boxes =
      ReadSurfelBoxes(RefinedSurfelDirectory(directory, level), boxes, mapping);
  BoxArray covered_by_child;
  BoxArray const* covered = nullptr;
  if (level + 1 < LevelCount(package)) {
    covered_by_child = amrex::coarsen(LevelBoxes(package, level + 1), 2);
    covered = &covered_by_child;
  }
  ValidateLevelFluidBoxes(boxes, covered, local_boxes,
                          level + 1 == LevelCount(package));
  if (level + 1 == LevelCount(package)) {
    ValidateFinestSurfelSupport(boxes, local_boxes);
  }
  return local_boxes;
}

std::vector<case_io::ReflectedTransportBoxData>
ReadRefinedTransportBoxes(std::string const& directory,
                          LoadedCasePackage const& package,
                          DistributionMapping const& finest_mapping) {
  AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
      IsSparseVersion(package.version) && package.has_surfels &&
          package.surfel_level == LevelCount(package) - 1,
      "Reflected transport read requires a finest-level case package.");
  int const level = package.surfel_level;
  auto const& boxes = LevelBoxes(package, level);
  auto const geometry = LevelGeometry(package, level);
  int const rank = ParallelDescriptor::MyProc();
  std::vector<case_io::ReflectedTransportBoxData> local_boxes;
  for (int box_id = 0; box_id < boxes.size(); ++box_id) {
    if (finest_mapping[box_id] != rank) {
      continue;
    }
    auto box = case_io::ReadReflectedTransportBox(directory, level, box_id);
    for (int d = 0; d < 3; ++d) {
      AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
          box.box_lower[d] == boxes[box_id].smallEnd(d) &&
              box.box_upper[d] == boxes[box_id].bigEnd(d) &&
              box.cell_size[d] == geometry.CellSize(d),
          "Reflected transport box geometry differs from case Header.");
    }
    local_boxes.push_back(std::move(box));
  }
  return local_boxes;
}

void ReadInitialMacros(std::string const& directory, MultiFab& macro_field) {
  ReadLevelInitialMacros(directory, 0, macro_field);
}

} // namespace lbm3d
