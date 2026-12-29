#include "BlockArchive.H"
#include "CaseInput.H"
#include "CasePackagePrivate.H"
#include "PackageManifest.H"
#include "MemoryInputBuffer.H"
#include "SurfelPackage.H"
#include "SurfelPackagePrivate.H"

#include <ArchiveCollectives.H>
#include <BoundaryGridValidation.H>
#include <FixedLevelGeometry.H>
#include <SpongeData.H>

#include <AMReX_Arena.H>
#include <AMReX_BLProfiler.H>
#include <AMReX_ParallelDescriptor.H>
#include <AMReX_MultiFab.H>

#include <cerrno>
#include <cstdio>
#include <filesystem>
#include <istream>
#include <string_view>
#include <sys/stat.h>
#include <vector>

using namespace amrex;

namespace lbm3d {

using namespace case_io::detail;

void case_io::detail::ReadArchiveText(std::string const& path,
                                      amrex::Vector<char>& bytes,
                                      bool required) {
  // The published file is immutable. Stat only on the reading rank before
  // AMReX sizes the receive buffers. Preserve its missing-file semantics.
  if (ParallelDescriptor::IOProcessor()) {
    struct stat info{};
    bool const found = ::stat(path.c_str(), &info) == 0;
    // Opening a FIFO would leave the other ranks waiting in the broadcast.
    if (found && !S_ISREG(info.st_mode))
      amrex::Abort("Archive metadata is not a regular file: " + path);
    if (found ? !FitsBroadcastText(info.st_size) : errno == EOVERFLOW)
      amrex::Abort("Archive metadata exceeds AMReX broadcast limit: " + path);
  }
  ParallelDescriptor::ReadAndBcastFile(path, bytes, required);
}

std::string case_io::detail::ReadCaseVersion(std::string const& directory) {
  std::string marker;
  {
    Vector<char> bytes;
    ReadArchiveText(directory + "/Complete", bytes, false);
    if (bytes.size() <= 1)
      throw std::runtime_error(
          "Missing or empty " + directory +
          "/Complete. This solver requires a published " + case_version_v25 +
          " or " + case_version_vismf +
          " case. A transport-only package cannot supply "
          "synchronized region fields. Do not copy completion markers.");
    case_io::MemoryInputBuffer input_buffer(bytes.data(), bytes.size() - 1);
    std::istream input(&input_buffer);
    input >> marker;
    std::string extra;
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
        !(input >> extra), "Case package Complete has extra records.");
  }
  AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
      SupportedCase(marker),
      std::string("Case package Complete requires ") + case_version_v25 +
          " or " + case_version_vismf + ": " + directory +
          "/Complete. Regenerate the package with this release.");
  return marker;
}

LoadedCasePackage ReadCasePackage(std::string const& directory) {
  Vector<char> buffer;
  return CaseInput::Read(directory, buffer);
}

CaseInput::CaseInput(std::string const& path)
    : directory(path), package(Read(directory, header)) {
  int const count = LevelCount(package);
  geometries.reserve(count);
  geometries.push_back(LevelGeometry(package, 0));
  for (int level = 1; level < count; ++level)
    geometries.push_back(
        grid::MakeFixedLevelGeometry(geometries.front(), level));
}

LoadedCasePackage CaseInput::Read(std::string const& directory,
                                  Vector<char>& buffer) {
  auto marker = ReadCaseVersion(directory);
  ReadArchiveText(directory + "/Header", buffer);
  std::string_view const header(buffer.data(), buffer.size() - 1);
  case_io::MemoryInputBuffer header_buffer(header);
  std::istream input(&header_buffer);
  std::string version;
  input >> version;
  AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
      version == marker,
      "Case package Header version is missing or differs from Complete: " +
          directory + "/Header; regenerate the package.");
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
    case BoundaryCondition::SlipWall:
    case BoundaryCondition::VelocityInlet:
    case BoundaryCondition::DensityOutlet:
    case BoundaryCondition::FarField:
      return true;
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
  bool has_refined_levels = false;
  input >> package.boundary.per_face >> has_refined_levels >>
      package.has_surfels;
  bool const eb = package.has_surfels;
  AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
      !input.fail() && (!eb || has_refined_levels) &&
          !(has_refined_levels && package.boundary.per_face),
      "Invalid V25 Header flags (per_face, refined, EB2).");
  if (package.boundary.per_face) {
    for (auto& state : package.boundary.states)
      input >> state.density >> state.velocity[0] >> state.velocity[1] >>
          state.velocity[2];
  } else {
    auto& velocity = package.boundary.reference_velocity;
    input >> package.boundary.reference_density >> velocity[0] >> velocity[1] >>
        velocity[2];
  }
  AMREX_ALWAYS_ASSERT_WITH_MESSAGE(!input.fail(),
                                   "Case package Header is incomplete.");
  AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
      BoundaryConfigurationValid(package.boundary),
      "Case package has an unsupported boundary face pairing for " + version +
          ". Check periodic pairs and the inlet/outlet axis.");
  bool const has_open_boundary = HasOpenBoundary(package.boundary);
  if (has_open_boundary || package.boundary.per_face) {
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
  if (eb) {
    std::string origin, scheme;
    double threshold = 0.;
    bool cover = true;
    input >> origin >> scheme >> package.eb_subdivisions >> threshold >> cover;
    bool const named = scheme == "D3Q19_SUBSTEP_BODIES_V1";
    if (named) {
      int count = 0;
      if (!(input >> count) || count <= 0)
        throw std::invalid_argument("Expected named EB2 bodies");
      for (int i = 0; i < count; ++i) {
        BodyRegion body;
        if (!(input >> body.name >> body.support))
          throw std::invalid_argument("Expected EB2 body name and support");
        package.bodies.push_back(body);
      }
      ValidateBodyRegions(package.bodies);
    }
    int const n = package.eb_subdivisions;
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
        !input.fail() && origin == "AMReX_EB2" &&
            (named || scheme == "D3Q19_SUBSTEP_V1") && package.has_surfels &&
            (n == 2 || n == 4 || n == 8) && threshold == 1.e-12 && !cover,
        "Invalid V25 EB2 reconstruction or transport metadata.");
  }
  int region_count = -1;
  input >> region_count;
  AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
      !input.fail() && region_count >= 0 && region_count <= 6,
      "V25 sponge Header requires zero to six regions.");
  bool const has_precomputed_sponge = region_count > 0;
  if (has_precomputed_sponge) {
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
        !package.boundary.per_face &&
            package.boundary.lo[0] == BoundaryCondition::VelocityInlet &&
            package.boundary.hi[0] == BoundaryCondition::DensityOutlet,
        "A sponge requires a shared x inlet/outlet pair.");
    sponge.regions.resize(region_count);
    for (SpongeRegion& region : sponge.regions) {
      input >> region.cells >> region.normal_axis >> region.upper_side >>
          region.maximum_strength;
    }
  }
  for (int d = 0; d < 3; ++d) {
    input >> package.prob_lo[d] >> package.prob_hi[d];
  }
  for (int d = 0; d < 3; ++d) {
    input >> package.blocking_factor[d] >> package.max_grid_size[d];
  }
  package.boxes.readFrom(input);
  AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
      !package.boxes.empty() && package.boxes.isDisjoint(),
      "Case package base boxes must cover their complete domain.");
  Box const base_domain = package.boxes.minimalBox();
  AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
      package.boxes.numPts() == base_domain.numPts(),
      "Case package base boxes must cover their complete domain.");
  AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
      BoundaryDomainValid(package.boundary, base_domain),
      "Case package inlet/outlet axis needs three cells; far-field axis "
      "needs two distinct boundary cells. Regenerate the package.");
  AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
      BoundaryLayoutValid(package.boundary, base_domain, package.boxes),
      "Case package inlet/outlet has a one-cell-thick boundary box; "
      "regenerate with larger blocking_factor or max_grid_size.");
  if (has_precomputed_sponge) {
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
        SpongeDefinitionValid(sponge, base_domain) &&
            SpongeFacesMatchBoundary(sponge, package.boundary),
        "V25 sponge regions need valid open or compatible mirror faces.");
    package.sponge_layout = BuildSpongeLayout(package.boxes, sponge);
  }
  int reserved_rank_count = -1;
  AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
      static_cast<bool>(input >> reserved_rank_count) &&
          reserved_rank_count == 0,
      "Case package contains a saved rank mapping; regenerate it without "
      "rank ownership.");
  if (has_refined_levels) {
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
      valid_yz &= periodic || ((eb || has_precomputed_sponge) && far_field) ||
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
    Box parent_region = base_domain;
    BoxArray parent_boxes = package.boxes;
    for (auto& child : package.refined_levels) {
      input >> child.ratio;
      input >> child.coarse_region;
      child.boxes.readFrom(input);
      AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
          !input.fail() && child.ratio == 2,
          "Case package has an incomplete or unsupported refined level.");
      ValidateRefinedChildGeometry(child.coarse_region, child.boxes,
                                   parent_region, parent_boxes, eb);
      parent_region = child.boxes.minimalBox();
      parent_boxes = child.boxes;
    }
    // Fine boxes nest inside the first patch, and Surfel support is checked
    // against the finest valid boxes when its records are read. Separating
    // this L0 patch therefore separates every Surfel support cell.
    if (eb) {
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
            "V25 sponge must stay one level-0 cell outside the first "
            "refined patch.");
      }
    }
    if (eb) {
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

  // Complete closes the layout. The manifest binds the package before mapping.
  // Do not silently fall back to an unsealed format if Manifest is lost.
  std::array<std::uint64_t, 5> verdict{};
  if (ParallelDescriptor::IOProcessor()) {
    try {
      ManifestRead check{package, header};
      auto const expected = PackageManifest(
          directory, LevelCount(package), package.has_surfels,
          !package.sponge_layout.boxes.empty(), version, &check);
      auto manifest = OpenPackageText(directory + "/Manifest");
      std::string data(expected.size(), '\0');
      manifest.read(data.data(), data.size());
      if (manifest && data == expected && manifest.peek() == EOF)
        verdict = {1, check.facets, check.support, check.prepared,
                   check.static_identity};
    } catch (std::exception const& error) {
      std::fprintf(stderr, "Case Manifest: %s\n", error.what());
    }
  }
  ParallelDescriptor::Bcast(verdict.data(), verdict.size(),
                            ParallelDescriptor::IOProcessorNumber());
  auto const [verified, facets, support, prepared, static_identity] = verdict;
  AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
      verified,
      std::string(
          "Missing or inconsistent Manifest (Header, algorithm, archive "
          "Identity, SurfaceSupportV2, EbRoutes, EbSamples or EB2 "
          "EbWork). ") +
          (version == case_version_v25 ? "V25 required. "
                                       : "VisMF required. ") +
          "Regenerate the case package.");
  package.has_native_support = prepared != 0;
  if (facets)
    package.facet_identity = std::to_string(facets);
  if (support)
    package.support_identity = std::to_string(support);
  // A delayed initializer must not resolve a relative name in a new cwd.
  package.files.directory = std::filesystem::absolute(directory).string();
  package.files.vismf = version == case_version_vismf;
  package.files.static_identity = static_identity;
  return package;
}

CaseFiles const&
LoadedCasePackage::FilesFor(std::string const& directory) const {
  AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
      files.directory == std::filesystem::absolute(directory).string(),
      "Case metadata belongs to a different package directory.");
  return files;
}

void LoadedCasePackage::BindHierarchyRegion(CaseRegion const& region) {
  region.Validate(LevelGeometry(*this, 0).CellSize(0));
  if (!regions.empty() || hierarchy_region || !has_surfels ||
      (!bodies.empty() &&
       (bodies.size() != 1 || bodies.front().name != region.body)) ||
      region.field_level != surfel_level ||
      region.motion_level > surfel_level || region.facet_identity.empty() ||
      region.facet_identity != facet_identity ||
      region.support_identity.empty() ||
      region.support_identity != support_identity ||
      (region.velocity != VelocityFrame::InertialAbsolute &&
       region.velocity != VelocityFrame::CorrectedRelative))
    throw std::invalid_argument(
        "incompatible hierarchy geometry or velocity body=" + region.body +
        " region=" + std::to_string(region.id) +
        " level=" + std::to_string(region.field_level));
  regions.push_back(region);
  hierarchy_region = region.id;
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
  if (level == 0)
    return base_geometry;
  return grid::MakeFixedLevelGeometry(base_geometry, level);
}

Geometry CaseGeometry(LoadedCasePackage const& package) {
  return LevelGeometry(package, 0);
}

void ReadLevelInitialMacros(std::string const& directory, int level,
                            MultiFab& macro_field) {
  AMREX_ALWAYS_ASSERT_WITH_MESSAGE(level >= 0,
                                   "Case level index must be nonnegative.");
  ReadPackageField(directory, InitialMacrosName(level), macro_field,
                   ReadCaseVersion(directory) == case_version_vismf);
}

void CaseFiles::ReadLevelInitialMacros(int level, MultiFab& field) const {
  AMREX_ALWAYS_ASSERT_WITH_MESSAGE(level >= 0,
                                   "Case level index must be nonnegative.");
  AMREX_ALWAYS_ASSERT(!directory.empty());
  ReadPackageField(directory, InitialMacrosName(level), field, vismf);
}

MultiFab CaseInput::LoadInitialMacros(CaseFiles const& files, int level,
                                      BoxArray const& boxes,
                                      DistributionMapping const& mapping) {
  AMREX_ALWAYS_ASSERT(level >= 0 && !files.directory.empty());
  MultiFab macros(boxes, mapping, 4, 0, MFInfo().SetArena(The_Cpu_Arena()));
  if (files.vismf)
    files.ReadLevelInitialMacros(level, macros);
  else
    case_io::ReadField(files.directory + "/" + InitialMacrosName(level), macros,
                       /*fresh_host=*/true);
  return macros;
}

std::vector<SurfelFluidCellData>
ReadRefinedSurfelFluidCells(std::string const& directory, int level,
                            int box_id) {
  return ReadSurfelFluidCells(RefinedSurfelDirectory(directory, level), box_id);
}

std::vector<SurfelBoxData>
ReadRefinedSurfelFacetBoxes(std::string const& directory,
                            LoadedCasePackage const& package,
                            DistributionMapping const& finest_mapping) {
  return case_io::ReadRefinedSurfelFacetBoxes(directory, package,
                                              finest_mapping);
}

std::vector<SurfelBoxData>
case_io::ReadRefinedSurfelFacetBoxes(std::string const& directory,
                                     LoadedCasePackage const& package,
                                     RecordLayout const& layout) {
  AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
      package.eb_subdivisions > 0 && SupportedCase(package.version) &&
          package.has_surfels &&
          package.surfel_level == LevelCount(package) - 1,
      "Surfel facet geometry requires a finest-level Surfel package.");
  return ReadSurfelRecords(
      RefinedSurfelDirectory(directory, package.surfel_level),
      LevelBoxes(package, package.surfel_level), layout, SurfelRecords::Facets);
}

std::vector<SurfelBoxData>
ReadRefinedFluidBoxes(std::string const& directory,
                      LoadedCasePackage const& package, int level,
                      DistributionMapping const& mapping) {
  return case_io::ReadRefinedFluidBoxes(directory, package, level, mapping);
}

std::vector<SurfelBoxData>
case_io::ReadRefinedFluidBoxes(std::string const& directory,
                               LoadedCasePackage const& package, int level,
                               RecordLayout const& layout) {
  BL_PROFILE("LBM.ReadRefinedFluidBoxes");
  AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
      SupportedCase(package.version) && package.has_surfels && level >= 0 &&
          level < LevelCount(package),
      "Multilevel fluid-volume records require a sparse Surfel package.");
  auto const& boxes = LevelBoxes(package, level);
  auto local_boxes = ReadSurfelRecords(RefinedSurfelDirectory(directory, level),
                                       boxes, layout, SurfelRecords::Fluid);
  BoxArray covered_by_child;
  BoxArray const* covered = nullptr;
  if (level + 1 < LevelCount(package)) {
    covered_by_child = amrex::coarsen(LevelBoxes(package, level + 1), 2);
    covered = &covered_by_child;
  }
  {
    BL_PROFILE("LBM.ValidateLevelFluidBoxes");
    ValidateLevelFluidBoxes(boxes, covered, local_boxes);
  }
  return local_boxes;
}

void ReadInitialMacros(std::string const& directory, MultiFab& macro_field) {
  ReadLevelInitialMacros(directory, 0, macro_field);
}

} // namespace lbm3d
