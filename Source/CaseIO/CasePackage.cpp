#include "CasePackage.H"

#include "CasePackagePrivate.H"
#include "MemoryInputBuffer.H"
#include "ReflectedTransportPackage.H"
#include "SurfelPackage.H"

#include <SpongeData.H>

#include <AMReX_GpuDevice.H>
#include <AMReX_ParallelDescriptor.H>
#include <AMReX_Print.H>
#include <AMReX_VisMF.H>

#include <algorithm>
#include <array>
#include <cstdlib>
#include <iomanip>
#include <istream>
#include <sstream>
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
      marker == case_version_v8 || marker == case_version_v9 ||
      marker == case_version_v10 || marker == case_version_v13 ||
      marker == case_version_v14 || marker == case_version_v15 ||
      marker == case_version_v17;
  AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
      marker != case_version_v16,
      "V16 sponge packages use the old global cap; regenerate this case "
      "with the current preprocessor to obtain V17.");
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
      version == case_version_v7 || version == case_version_v8 ||
      version == case_version_v9 || version == case_version_v10 ||
      has_precomputed_sponge || sparse_layout;
  bool const has_sponge_fields =
      version == case_version_v8 || version == case_version_v9 ||
      version == case_version_v10 || sparse_layout || has_precomputed_sponge;
  bool has_refined_levels = version == case_version_v10 || sparse_layout;
  LoadedCasePackage package;
  SpongeDefinition sponge;
  package.version = version;
  input >> package.units;
  AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
      package.units == "dimensionless",
      "Case package requires dimensionless units.");
  for (int d = 0; d < 3; ++d) {
    int lo = 0;
    int hi = 0;
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
        static_cast<bool>(input >> lo >> hi),
        "Case package Header is missing boundary conditions.");
    int const max_boundary =
        version == case_version_v9 || version == case_version_v15 ||
                has_precomputed_sponge
            ? static_cast<int>(BoundaryCondition::FarField)
            : (has_open_boundary_fields
                   ? static_cast<int>(BoundaryCondition::PressureOutlet)
                   : static_cast<int>(BoundaryCondition::NoSlipWall));
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
        lo >= 0 && lo <= max_boundary && hi >= 0 && hi <= max_boundary,
        "Case package has an unsupported boundary type.");
    package.boundary.lo[d] = static_cast<BoundaryCondition>(lo);
    package.boundary.hi[d] = static_cast<BoundaryCondition>(hi);
  }
  input >> package.uniform_body_force.x >> package.uniform_body_force.y >>
      package.uniform_body_force.z;
  if (has_open_boundary_fields) {
    input >> package.has_surfels >> package.boundary.inlet_velocity[0] >>
        package.boundary.inlet_velocity[1] >>
        package.boundary.inlet_velocity[2] >> package.boundary.outlet_density;
    if (has_sponge_fields) {
      input >> package.boundary.inlet_sponge_width_cells;
      if (version == case_version_v14 || version == case_version_v15 ||
          has_precomputed_sponge) {
        input >> package.boundary.outlet_sponge_width_cells;
      } else {
        package.boundary.outlet_sponge_width_cells =
            package.boundary.inlet_sponge_width_cells;
      }
    }
  }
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
  if (has_precomputed_sponge) {
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
        SpongeDefinitionValid(sponge, package.boxes.minimalBox()) &&
            SpongeFacesMatchBoundary(sponge, package.boundary) &&
            package.boundary.inlet_sponge_width_cells == 0 &&
            package.boundary.outlet_sponge_width_cells == 0,
        "V17 sponge regions need open boundary faces and zero legacy widths.");
    package.sponge_layout = BuildSpongeLayout(package.boxes, sponge);
  }
  int saved_ranks = 0;
  AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
      static_cast<bool>(input >> saved_ranks) && saved_ranks >= 0,
      "Case package Header has an invalid saved rank count.");
  if (saved_ranks > 0) {
    package.recommended_mapping.resize(package.boxes.size());
    for (int& owner : package.recommended_mapping) {
      input >> owner;
    }
    package.recommended_rank_signatures.resize(saved_ranks);
    for (auto& signature : package.recommended_rank_signatures) {
      input >> std::quoted(signature);
    }
  }
  AMREX_ALWAYS_ASSERT_WITH_MESSAGE(!input.fail(),
                                   "Case package Header is incomplete.");
  bool const any_far_field =
      package.boundary.lo[1] == BoundaryCondition::FarField ||
      package.boundary.lo[2] == BoundaryCondition::FarField;
  if ((package.boundary.lo[0] == BoundaryCondition::VelocityInlet &&
       package.boundary.hi[0] == BoundaryCondition::PressureOutlet) ||
      any_far_field) {
    ValidateOpenBoundaryParameters(package.boundary);
  }
  for (int owner : package.recommended_mapping) {
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
        owner >= 0 && owner < saved_ranks,
        "Case package mapping contains an invalid rank.");
  }
  if (has_refined_levels) {
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
        package.has_surfels == sparse_layout,
        "Refined packages must pair Surfels with a sparse transport layout.");
    bool const periodic_x =
        package.boundary.lo[0] == BoundaryCondition::Periodic &&
        package.boundary.hi[0] == BoundaryCondition::Periodic;
    bool const open_x =
        package.boundary.lo[0] == BoundaryCondition::VelocityInlet &&
        package.boundary.hi[0] == BoundaryCondition::PressureOutlet;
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
      valid_yz &= periodic ||
                  ((version == case_version_v15 || has_precomputed_sponge) &&
                   far_field);
    }
    bool const zero_force = package.uniform_body_force.x == 0.0 &&
                            package.uniform_body_force.y == 0.0 &&
                            package.uniform_body_force.z == 0.0;
    bool const sponge_fits = SpongeWidthsFit(
        package.boundary, package.boxes.minimalBox().length(0), open_x);
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
        valid_yz && zero_force && sponge_fits,
        "Refined package requires zero force, paired periodic or far-field "
        "y/z faces, and a supported "
        "sponge width.");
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
      if (saved_ranks > 0) {
        child.recommended_mapping.resize(child.boxes.size());
        for (int& owner : child.recommended_mapping) {
          input >> owner;
          AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
              owner >= 0 && owner < saved_ranks,
              "Refined case mapping contains an invalid rank.");
        }
      }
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
      if (HasSponge(package.boundary)) {
        Box const& first_patch = package.refined_levels.front().coarse_region;
        Box const domain = package.boxes.minimalBox();
        AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
            first_patch.smallEnd(0) >=
                    domain.smallEnd(0) +
                        package.boundary.inlet_sponge_width_cells + 1 &&
                first_patch.bigEnd(0) <=
                    domain.bigEnd(0) -
                        package.boundary.outlet_sponge_width_cells - 1,
            "First refined patch must stay outside both level-0 "
            "open-boundary sponge layers.");
      }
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
  for (int child = 0; child < level; ++child) {
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
        case_io::detail::CanRefineByTwo(domain),
        "Case level geometry exceeds AMReX index or point-count range.");
    domain.refine(2);
  }
  Array<int, 3> periodic{};
  for (int d = 0; d < 3; ++d) {
    periodic[d] = package.boundary.lo[d] == BoundaryCondition::Periodic;
  }
  RealBox bounds(package.prob_lo, package.prob_hi);
  return {domain, bounds, 0, periodic};
}

Geometry CaseGeometry(LoadedCasePackage const& package) {
  return LevelGeometry(package, 0);
}

DistributionMapping SelectLevelMapping(LoadedCasePackage const& package,
                                       int level, bool report_details) {
  auto const& boxes = LevelBoxes(package, level);
  auto const& recommended =
      level == 0 ? package.recommended_mapping
                 : package.refined_levels[level - 1].recommended_mapping;
  bool const has_recommendation = !recommended.empty();
  bool const rank_count_matches = package.recommended_rank_signatures.size() ==
                                  ParallelDescriptor::NProcs();
  bool use_mapping = has_recommendation && rank_count_matches;
  if (use_mapping) {
    int const rank = ParallelDescriptor::MyProc();
    use_mapping =
        package.recommended_rank_signatures[rank] == CurrentRankSignature();
    ParallelDescriptor::ReduceBoolAnd(use_mapping);
  }
  char const* reason = use_mapping           ? "matched"
                       : !has_recommendation ? "no_recommendation"
                       : !rank_count_matches ? "rank_count_mismatch"
                                             : "hardware_mismatch";
  Print() << "CASE PACKAGE "
          << (level == 0 ? "mapping="
                         : "level" + std::to_string(level) + "_mapping=")
          << (use_mapping ? "recommended" : "remapped") << " reason=" << reason
          << '\n';
  DistributionMapping mapping = use_mapping ? DistributionMapping(recommended)
                                            : DistributionMapping(boxes);
  if (report_details) {
    char const* visible = std::getenv("CUDA_VISIBLE_DEVICES");
#ifdef AMREX_USE_GPU
    int const device_id = Gpu::Device::deviceId();
#else
    int const device_id = -1;
#endif
    std::ostringstream metadata;
    metadata << "device_id=" << device_id
             << " visible_devices=" << (visible == nullptr ? "unset" : visible);
    std::string const local_metadata = metadata.str();
    std::string const local_signature = CurrentRankSignature();
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
        local_metadata.size() + local_signature.size() + 2 <=
            mapping_report_bytes,
        "Rank mapping report exceeds its metadata field size.");
    // Pack two strings so only the I/O rank needs to print mapping rows.
    std::array<char, mapping_report_bytes> local_bytes{};
    std::copy(local_metadata.begin(), local_metadata.end(),
              local_bytes.begin());
    std::copy(local_signature.begin(), local_signature.end(),
              local_bytes.begin() + local_metadata.size() + 1);
    int const ranks = ParallelDescriptor::NProcs();
    std::vector<char> gathered;
    if (ParallelDescriptor::IOProcessor()) {
      gathered.resize(static_cast<std::size_t>(ranks) * mapping_report_bytes);
    }
    ParallelDescriptor::Gather(local_bytes.data(), mapping_report_bytes,
                               gathered.data(), mapping_report_bytes,
                               ParallelDescriptor::IOProcessorNumber());
    if (ParallelDescriptor::IOProcessor()) {
      std::vector<int> box_counts(ranks);
      std::vector<Long> cell_counts(ranks);
      std::vector<std::string> box_ids(ranks);
      auto const& owners = mapping.ProcessorMap();
      for (int box = 0; box < boxes.size(); ++box) {
        int const rank = owners[box];
        if (box_counts[rank]++ != 0) {
          box_ids[rank] += ',';
        }
        box_ids[rank] += std::to_string(box);
        cell_counts[rank] += boxes[box].numPts();
      }
      std::string const level_label =
          level == 0 ? "" : "level=" + std::to_string(level) + " ";
      for (int rank = 0; rank < ranks; ++rank) {
        char const* metadata =
            gathered.data() +
            static_cast<std::size_t>(rank) * mapping_report_bytes;
        std::string const rank_metadata(metadata);
        std::string const rank_signature(metadata + rank_metadata.size() + 1);
        Print() << "CASE_MAPPING " << level_label << "rank=" << rank << ' '
                << rank_metadata << " boxes=" << box_counts[rank]
                << " cells=" << cell_counts[rank]
                << " box_ids=" << box_ids[rank]
                << " hardware=" << rank_signature << '\n';
      }
    }
  }
  return mapping;
}

DistributionMapping SelectCaseMapping(LoadedCasePackage const& package,
                                      bool report_details) {
  return SelectLevelMapping(package, 0, report_details);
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
