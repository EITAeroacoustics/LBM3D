#include "CasePackage.H"

#include <AMReX_GpuDevice.H>
#include <AMReX_Math.H>
#include <AMReX_ParReduce.H>
#include <AMReX_ParallelDescriptor.H>
#include <AMReX_Print.H>
#include <AMReX_VisMF.H>

#include <mpi.h>

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <limits>
#include <sstream>
#include <vector>

using namespace amrex;

namespace lbm3d {

namespace {

constexpr char const* case_version_v4 = "LBM3D_CASE_V4";
constexpr char const* case_version_v6 = "LBM3D_CASE_V6";
constexpr char const* case_version_v7 = "LBM3D_CASE_V7";
constexpr char const* case_version_v8 = "LBM3D_CASE_V8";
constexpr char const* case_version_v10 = "LBM3D_CASE_V10";
constexpr int signature_bytes = 256;

std::string CurrentRankSignature() {
  char host[MPI_MAX_PROCESSOR_NAME];
  int length = 0;
  MPI_Get_processor_name(host, &length);
  std::ostringstream text;
  text << std::string(host, length) << '|' << Gpu::Device::deviceName() << '|'
       << Gpu::Device::devicePropMajor() << '.'
       << Gpu::Device::devicePropMinor() << '|'
       << Gpu::Device::totalGlobalMem();
  return text.str();
}

void ValidateInitialMacros(MultiFab const& macro_field) {
  auto const fields = macro_field.const_arrays();
  Long invalid_cells = ParReduce(
      TypeList<ReduceOpSum>{}, TypeList<Long>{}, macro_field, IntVect(0),
      [=] AMREX_GPU_DEVICE(int box, int i, int j,
                           int k) noexcept -> GpuTuple<Long> {
        auto const& field = fields[box];
        bool const valid = Math::isfinite(field(i, j, k, 0)) &&
                           field(i, j, k, 0) > 0.0 &&
                           Math::isfinite(field(i, j, k, 1)) &&
                           Math::isfinite(field(i, j, k, 2)) &&
                           Math::isfinite(field(i, j, k, 3));
        return {valid ? Long(0) : Long(1)};
      });
  ParallelDescriptor::ReduceLongSum(invalid_cells);
  AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
      invalid_cells == 0,
      "Initial macro field has nonfinite values or nonpositive density.");
}

bool CanRefineByTwo(Box const& box) {
  if (!box.ok()) {
    return false;
  }
  std::uint64_t volume = 1;
  auto const max_points =
      static_cast<std::uint64_t>(std::numeric_limits<amrex::Long>::max());
  for (int d = 0; d < 3; ++d) {
    std::int64_t const lo = 2 * static_cast<std::int64_t>(box.smallEnd(d));
    std::int64_t const hi = 2 * static_cast<std::int64_t>(box.bigEnd(d)) + 1;
    if (lo < std::numeric_limits<int>::min() ||
        lo > std::numeric_limits<int>::max() ||
        hi < std::numeric_limits<int>::min() ||
        hi > std::numeric_limits<int>::max()) {
      return false;
    }
    auto const extent = static_cast<std::uint64_t>(hi - lo + 1);
    if (volume > max_points / extent) {
      return false;
    }
    volume *= extent;
  }
  return true;
}

} // namespace

static void WriteCasePackageImpl(
    std::string const& directory, Geometry const& geom,
    MultiFab const& macro_field, BoundaryConditions const& boundary,
    BodyForce const& uniform_body_force, IntVect const& blocking_factor,
    IntVect const& max_grid_size, bool save_mapping,
    std::vector<SurfelBoxData> const* local_surfels) {
  bool const open_boundary =
      boundary.lo[0] == BoundaryCondition::VelocityInlet ||
      boundary.hi[0] == BoundaryCondition::PressureOutlet;
  AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
      boundary.sponge_width_cells >= 0 &&
          (open_boundary || boundary.sponge_width_cells == 0) &&
          boundary.sponge_width_cells < (geom.Domain().length(0) + 1) / 2,
      "Case sponge width must be nonnegative, require x-open boundaries, and "
      "be less than half the streamwise domain.");
  char const* version =
      local_surfels == nullptr ? case_version_v4 : case_version_v6;
  if (open_boundary) {
    version =
        boundary.sponge_width_cells > 0 ? case_version_v8 : case_version_v7;
  }
  AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
      macro_field.nComp() == 4 && macro_field.nGrow() == 0,
      "Case package requires four valid-only macro fields.");
  ValidateInitialMacros(macro_field);
  int const ranks = ParallelDescriptor::NProcs();
  std::vector<char> local_signature(signature_bytes, '\0');
  std::vector<char> signatures;
  if (save_mapping) {
    std::string const signature = CurrentRankSignature();
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
        signature.size() < signature_bytes,
        "Rank hardware signature exceeds package field size.");
    std::copy(signature.begin(), signature.end(), local_signature.begin());
    if (ParallelDescriptor::IOProcessor()) {
      signatures.resize(ranks * signature_bytes);
    }
    ParallelDescriptor::Gather(local_signature.data(), signature_bytes,
                               signatures.data(), signature_bytes,
                               ParallelDescriptor::IOProcessorNumber());
  }

  if (ParallelDescriptor::IOProcessor()) {
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
        std::filesystem::create_directories(directory),
        "Case package output directory must not already exist.");
  }
  ParallelDescriptor::Barrier();
  VisMF::Write(macro_field, directory + "/InitialMacros");
  if (local_surfels != nullptr) {
    WriteSurfelBoxes(directory, macro_field.boxArray(),
                     macro_field.DistributionMap(), *local_surfels);
  }

  if (ParallelDescriptor::IOProcessor()) {
    std::ofstream header(directory + "/Header");
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(header.good(),
                                     "Could not write case package Header.");
    header << std::setprecision(17) << version << '\n';
    header << "dimensionless\n";
    for (int d = 0; d < 3; ++d) {
      header << static_cast<int>(boundary.lo[d]) << ' '
             << static_cast<int>(boundary.hi[d]) << ' ';
    }
    header << '\n'
           << uniform_body_force.x << ' ' << uniform_body_force.y << ' '
           << uniform_body_force.z << '\n';
    if (open_boundary) {
      header << (local_surfels != nullptr) << ' ' << boundary.inlet_velocity[0]
             << ' ' << boundary.inlet_velocity[1] << ' '
             << boundary.inlet_velocity[2] << ' ' << boundary.outlet_density
             << '\n';
      if (version == case_version_v8) {
        header << boundary.sponge_width_cells << '\n';
      }
    }
    for (int d = 0; d < 3; ++d) {
      header << geom.ProbLo(d) << ' ' << geom.ProbHi(d) << ' ';
    }
    header << '\n';
    for (int d = 0; d < 3; ++d) {
      header << blocking_factor[d] << ' ' << max_grid_size[d] << ' ';
    }
    header << '\n';
    macro_field.boxArray().writeOn(header);
    header << '\n' << (save_mapping ? ranks : 0) << '\n';
    if (save_mapping) {
      for (int owner : macro_field.DistributionMap().ProcessorMap()) {
        header << owner << ' ';
      }
      header << '\n';
      for (int r = 0; r < ranks; ++r) {
        header << std::quoted(
                      std::string(signatures.data() + r * signature_bytes))
               << '\n';
      }
    }
    header.close();
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
        header.good(), "Could not finish writing case package Header.");
    std::ofstream complete(directory + "/Complete");
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(complete.good(),
                                     "Could not write case package Complete.");
    complete << version << '\n';
    complete.close();
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(complete.good(),
                                     "Could not finish case package Complete.");
  }
  ParallelDescriptor::Barrier();
}

void WriteCasePackage(std::string const& directory, Geometry const& geom,
                      MultiFab const& macro_field,
                      BoundaryConditions const& boundary,
                      BodyForce const& uniform_body_force,
                      IntVect const& blocking_factor,
                      IntVect const& max_grid_size, bool save_mapping) {
  WriteCasePackageImpl(directory, geom, macro_field, boundary,
                       uniform_body_force, blocking_factor, max_grid_size,
                       save_mapping, nullptr);
}

void WriteSurfelCasePackage(std::string const& directory, Geometry const& geom,
                            MultiFab const& macro_field,
                            BoundaryConditions const& boundary,
                            BodyForce const& uniform_body_force,
                            IntVect const& blocking_factor,
                            IntVect const& max_grid_size, bool save_mapping,
                            std::vector<SurfelBoxData> const& local_surfels) {
  WriteCasePackageImpl(directory, geom, macro_field, boundary,
                       uniform_body_force, blocking_factor, max_grid_size,
                       save_mapping, &local_surfels);
}

void WriteRefinedCasePackage(
    std::string const& directory, Geometry const& coarse_geometry,
    BoxArray const& coarse_boxes, DistributionMapping const& coarse_mapping,
    std::vector<RefinedLevelInput> const& refined_levels,
    InitialMacroFill const& fill_macros, BoundaryConditions const& boundary,
    BodyForce const& uniform_body_force, IntVect const& blocking_factor,
    IntVect const& max_grid_size, bool save_mapping) {
  AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
      !refined_levels.empty() && refined_levels.size() <= 16 && fill_macros,
      "V10 writing requires 1 to 16 refined levels and an initial-field "
      "callback.");
  AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
      coarse_boxes.isDisjoint() &&
          coarse_boxes.minimalBox() == coarse_geometry.Domain() &&
          coarse_boxes.numPts() == coarse_geometry.Domain().numPts(),
      "V10 base boxes must cover the complete coarse domain.");
  AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
      uniform_body_force.x == 0.0 && uniform_body_force.y == 0.0 &&
          uniform_body_force.z == 0.0 && boundary.sponge_width_cells == 0,
      "V10 fixed refinement requires zero force and no open-boundary sponge.");
  for (int d = 0; d < 3; ++d) {
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
        boundary.lo[d] == BoundaryCondition::Periodic &&
            boundary.hi[d] == BoundaryCondition::Periodic &&
            coarse_geometry.isPeriodic(d),
        "V10 fixed refinement requires paired periodic boundaries.");
  }
  Box parent_region = coarse_geometry.Domain();
  for (auto const& child : refined_levels) {
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
        child.coarse_region.ok() && CanRefineByTwo(child.coarse_region) &&
            amrex::grow(parent_region, -2).contains(child.coarse_region),
        "Each V10 refined region must fit integer index and point-count "
        "ranges and stay two cells inside its parent patch.");
    Box const child_region = amrex::refine(child.coarse_region, 2);
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
        !child.boxes.empty() && child.boxes.isDisjoint() &&
            child.boxes.minimalBox() == child_region &&
            child.boxes.numPts() == child_region.numPts(),
        "Each V10 child layout must cover exactly its refined parent region.");
    for (int index = 0; index < child.boxes.size(); ++index) {
      for (int d = 0; d < 3; ++d) {
        AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
            child.boxes[index].smallEnd(d) % 2 == 0 &&
                child.boxes[index].bigEnd(d) % 2 != 0,
            "V10 child boxes must align with complete parent-cell volumes.");
      }
    }
    parent_region = child_region;
  }

  int const ranks = ParallelDescriptor::NProcs();
  std::vector<char> local_signature(signature_bytes, '\0');
  std::vector<char> signatures;
  if (save_mapping) {
    std::string const signature = CurrentRankSignature();
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
        signature.size() < signature_bytes,
        "Rank hardware signature exceeds package field size.");
    std::copy(signature.begin(), signature.end(), local_signature.begin());
    if (ParallelDescriptor::IOProcessor()) {
      signatures.resize(ranks * signature_bytes);
    }
    ParallelDescriptor::Gather(local_signature.data(), signature_bytes,
                               signatures.data(), signature_bytes,
                               ParallelDescriptor::IOProcessorNumber());
  }

  if (ParallelDescriptor::IOProcessor()) {
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
        std::filesystem::create_directories(directory),
        "Case package output directory must not already exist.");
  }
  ParallelDescriptor::Barrier();

  std::array<Real, 3> prob_lo;
  std::array<Real, 3> prob_hi;
  Array<int, 3> periodic{};
  for (int d = 0; d < 3; ++d) {
    prob_lo[d] = coarse_geometry.ProbLo(d);
    prob_hi[d] = coarse_geometry.ProbHi(d);
    periodic[d] = 1;
  }
  Box level_domain = coarse_geometry.Domain();
  for (int level = 0; level <= static_cast<int>(refined_levels.size());
       ++level) {
    auto const& boxes =
        level == 0 ? coarse_boxes : refined_levels[level - 1].boxes;
    auto const& mapping =
        level == 0 ? coarse_mapping : refined_levels[level - 1].mapping;
    Geometry const level_geometry(level_domain, RealBox(prob_lo, prob_hi), 0,
                                  periodic);
    {
      MultiFab macros(boxes, mapping, 4, 0);
      fill_macros(level, macros, level_geometry);
      ValidateInitialMacros(macros);
      VisMF::Write(macros, directory + "/InitialMacros" +
                               (level == 0 ? "" : "_" + std::to_string(level)));
    }
    if (level < static_cast<int>(refined_levels.size())) {
      AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
          CanRefineByTwo(level_domain),
          "V10 level geometry would exceed AMReX index or point-count range.");
      level_domain.refine(2);
    }
  }

  if (ParallelDescriptor::IOProcessor()) {
    std::ofstream header(directory + "/Header");
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(header.good(),
                                     "Could not write case package Header.");
    header << std::setprecision(17) << case_version_v10 << '\n';
    header << "dimensionless\n";
    for (int d = 0; d < 3; ++d) {
      header << static_cast<int>(boundary.lo[d]) << ' '
             << static_cast<int>(boundary.hi[d]) << ' ';
    }
    header << '\n'
           << uniform_body_force.x << ' ' << uniform_body_force.y << ' '
           << uniform_body_force.z << '\n';
    header << 0 << ' ' << boundary.inlet_velocity[0] << ' '
           << boundary.inlet_velocity[1] << ' ' << boundary.inlet_velocity[2]
           << ' ' << boundary.outlet_density << '\n'
           << boundary.sponge_width_cells << '\n';
    for (int d = 0; d < 3; ++d) {
      header << coarse_geometry.ProbLo(d) << ' ' << coarse_geometry.ProbHi(d)
             << ' ';
    }
    header << '\n';
    for (int d = 0; d < 3; ++d) {
      header << blocking_factor[d] << ' ' << max_grid_size[d] << ' ';
    }
    header << '\n';
    coarse_boxes.writeOn(header);
    header << '\n' << (save_mapping ? ranks : 0) << '\n';
    if (save_mapping) {
      for (int owner : coarse_mapping.ProcessorMap()) {
        header << owner << ' ';
      }
      header << '\n';
      for (int rank = 0; rank < ranks; ++rank) {
        header << std::quoted(
                      std::string(signatures.data() + rank * signature_bytes))
               << '\n';
      }
    }
    header << refined_levels.size() << '\n';
    for (auto const& child : refined_levels) {
      header << 2 << '\n' << child.coarse_region << '\n';
      child.boxes.writeOn(header);
      header << '\n';
      if (save_mapping) {
        for (int owner : child.mapping.ProcessorMap()) {
          header << owner << ' ';
        }
        header << '\n';
      }
    }
    header.close();
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
        header.good(), "Could not finish writing case package Header.");
    std::ofstream complete(directory + "/Complete");
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(complete.good(),
                                     "Could not write case package Complete.");
    complete << case_version_v10 << '\n';
    complete.close();
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(complete.good(),
                                     "Could not finish case package Complete.");
  }
  ParallelDescriptor::Barrier();
}

LoadedCasePackage ReadCasePackage(std::string const& directory) {
  Vector<char> buffer;
  ParallelDescriptor::ReadAndBcastFile(directory + "/Complete", buffer);
  std::istringstream complete_input(std::string(buffer.data()));
  std::string marker;
  complete_input >> marker;
  AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
      marker == case_version_v4 || marker == case_version_v6 ||
          marker == case_version_v7 || marker == case_version_v8 ||
          marker == case_version_v10,
      "Case package is incomplete or has an unsupported version.");
  buffer.clear();
  ParallelDescriptor::ReadAndBcastFile(directory + "/Header", buffer);
  std::istringstream input(std::string(buffer.data()));
  std::string version;
  input >> version;
  AMREX_ALWAYS_ASSERT_WITH_MESSAGE(version == marker,
                                   "Unsupported LBM3D case package version.");
  LoadedCasePackage package;
  package.version = version;
  package.has_surfels = version == case_version_v6;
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
    int const max_boundary = version == case_version_v7 ||
                                     version == case_version_v8 ||
                                     version == case_version_v10
                                 ? 3
                                 : 1;
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
        lo >= 0 && lo <= max_boundary && hi >= 0 && hi <= max_boundary,
        "Case package has an unsupported boundary type.");
    package.boundary.lo[d] = static_cast<BoundaryCondition>(lo);
    package.boundary.hi[d] = static_cast<BoundaryCondition>(hi);
  }
  input >> package.uniform_body_force.x >> package.uniform_body_force.y >>
      package.uniform_body_force.z;
  if (version == case_version_v7 || version == case_version_v8 ||
      version == case_version_v10) {
    input >> package.has_surfels >> package.boundary.inlet_velocity[0] >>
        package.boundary.inlet_velocity[1] >>
        package.boundary.inlet_velocity[2] >> package.boundary.outlet_density;
    if (version == case_version_v8 || version == case_version_v10) {
      input >> package.boundary.sponge_width_cells;
    }
  }
  for (int d = 0; d < 3; ++d) {
    input >> package.prob_lo[d] >> package.prob_hi[d];
  }
  for (int d = 0; d < 3; ++d) {
    input >> package.blocking_factor[d] >> package.max_grid_size[d];
  }
  package.boxes.readFrom(input);
  AMREX_ALWAYS_ASSERT_WITH_MESSAGE(!package.boxes.empty(),
                                   "Case package has no base grid boxes.");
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
  for (int owner : package.recommended_mapping) {
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
        owner >= 0 && owner < saved_ranks,
        "Case package mapping contains an invalid rank.");
  }
  if (version == case_version_v10) {
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
        !package.has_surfels,
        "Fixed refined packages do not yet support Surfel geometry.");
    int refined_count = 0;
    input >> refined_count;
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
        !input.fail() && refined_count > 0 && refined_count <= 16,
        "V10 case package requires 1 to 16 refined levels.");
    package.refined_levels.resize(refined_count);
    Box parent_region = package.boxes.minimalBox();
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
          !input.fail() && child.ratio == 2 && child.coarse_region.ok() &&
              CanRefineByTwo(child.coarse_region) &&
              amrex::grow(parent_region, -2).contains(child.coarse_region),
          "V10 refined region exceeds AMReX index or point-count range or "
          "its parent patch.");
      Box const child_region = amrex::refine(child.coarse_region, 2);
      AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
          !child.boxes.empty() && child.boxes.isDisjoint() &&
              child.boxes.minimalBox() == child_region &&
              child.boxes.numPts() == child_region.numPts(),
          "Case package has an invalid nested 2:1 refined region.");
      for (int index = 0; index < child.boxes.size(); ++index) {
        Box const& box = child.boxes[index];
        for (int d = 0; d < 3; ++d) {
          AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
              box.smallEnd(d) % 2 == 0 && box.bigEnd(d) % 2 != 0,
              "Refined boxes must align with parent-cell boundaries.");
        }
      }
      parent_region = child.boxes.minimalBox();
    }
  }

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
        CanRefineByTwo(domain),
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
  bool use_mapping = package.recommended_rank_signatures.size() ==
                     ParallelDescriptor::NProcs();
  if (use_mapping) {
    int const rank = ParallelDescriptor::MyProc();
    use_mapping =
        package.recommended_rank_signatures[rank] == CurrentRankSignature();
    ParallelDescriptor::ReduceBoolAnd(use_mapping);
  }
  Print() << "CASE PACKAGE "
          << (level == 0 ? "mapping="
                         : "level" + std::to_string(level) + "_mapping=")
          << (use_mapping ? "recommended" : "remapped") << '\n';
  DistributionMapping mapping = use_mapping ? DistributionMapping(recommended)
                                            : DistributionMapping(boxes);
  if (report_details) {
    int const rank = ParallelDescriptor::MyProc();
    int local_boxes = 0;
    Long local_cells = 0;
    std::ostringstream box_ids;
    auto const& owners = mapping.ProcessorMap();
    for (int box = 0; box < boxes.size(); ++box) {
      if (owners[box] == rank) {
        ++local_boxes;
        local_cells += boxes[box].numPts();
        box_ids << (local_boxes == 1 ? "" : ",") << box;
      }
    }
    char const* visible = std::getenv("CUDA_VISIBLE_DEVICES");
    std::string const level_label =
        level == 0 ? "" : "level=" + std::to_string(level) + " ";
    AllPrint() << "CASE_MAPPING " << level_label << "rank=" << rank
               << " device_id=" << Gpu::Device::deviceId()
               << " visible_devices="
               << (visible == nullptr ? "unset" : visible)
               << " boxes=" << local_boxes << " cells=" << local_cells
               << " box_ids=" << box_ids.str()
               << " hardware=" << CurrentRankSignature() << '\n';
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

void ReadInitialMacros(std::string const& directory, MultiFab& macro_field) {
  ReadLevelInitialMacros(directory, 0, macro_field);
}

} // namespace lbm3d
