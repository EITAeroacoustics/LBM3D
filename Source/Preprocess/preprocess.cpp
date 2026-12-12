#include "CasePackageWriter.H"
#include "PreprocessGrid.H"

#include <InitialMacroWriter.H>
#include <InputSession.H>
#include <BoundaryGridValidation.H>
#include <ParallelGeometry.H>
#include <ReflectedTransportWriter.H>
#include <SurfacePreparation.H>
#include <SurfelPackageWriter.H>
#include <SpongeData.H>
#include <UniformCase.H>

#if LBM_HAS_BENCHMARK_CASES
#include <SphereCase.H>
#include <SquareDuctCase.H>
#include <TGVCase.H>
#endif

#include <AMReX.H>
#include <AMReX_Geometry.H>
#include <AMReX_ParallelDescriptor.H>
#include <AMReX_ParmParse.H>
#include <AMReX_Print.H>
#include <AMReX_VisMF.H>

#include <mpi.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <exception>
#include <iomanip>
#include <optional>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

namespace {

void FillInitialMacros(amrex::MultiFab& macros, amrex::Geometry const& geometry,
                       lbm3d::PreprocessCase const& preprocess_case) {
  lbm3d::InitialMacroWriter writer(macros, geometry);
  preprocess_case.initial_condition(writer);
  AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
      writer.IsFilled(),
      "Case must fill every initial macro field exactly once.");
}

void CheckSurfelTolerance(char const* name, double value, double upper_bound) {
  if (!(std::isfinite(value) && value > 0.0 && value < upper_bound)) {
    amrex::Abort(std::string("surfel.") + name + " must be finite and in (0, " +
                 std::to_string(upper_bound) + ").");
  }
}

lbm3d::preprocess::SurfelTolerances ReadSurfelTolerances() {
  lbm3d::preprocess::SurfelTolerances tolerances;
  amrex::ParmParse surfel_pp("surfel");
  surfel_pp.query("clipping_fraction", tolerances.clipping_fraction);
  surfel_pp.query("area_fraction", tolerances.area_fraction);
  surfel_pp.query("grazing_fraction", tolerances.grazing_fraction);
  surfel_pp.query("fluid_zero_fraction", tolerances.fluid_zero_fraction);
  surfel_pp.query("target_partition_fraction",
                  tolerances.target_partition_fraction);
  surfel_pp.query("binary_convexity_roundoff_factor",
                  tolerances.binary_convexity_roundoff_factor);
  CheckSurfelTolerance("clipping_fraction", tolerances.clipping_fraction, 0.5);
  CheckSurfelTolerance("area_fraction", tolerances.area_fraction, 1.0);
  CheckSurfelTolerance("grazing_fraction", tolerances.grazing_fraction, 1.0);
  CheckSurfelTolerance("fluid_zero_fraction", tolerances.fluid_zero_fraction,
                       0.5);
  CheckSurfelTolerance("target_partition_fraction",
                       tolerances.target_partition_fraction, 1.0);
  if (!(std::isfinite(tolerances.binary_convexity_roundoff_factor) &&
        tolerances.binary_convexity_roundoff_factor >= 0.0 &&
        tolerances.binary_convexity_roundoff_factor <= 4.0)) {
    amrex::Abort("surfel.binary_convexity_roundoff_factor must be finite "
                 "and in [0, 4].");
  }
  std::ostringstream message;
  message << std::setprecision(17) << "SURFEL_TOLERANCES clipping_fraction="
          << tolerances.clipping_fraction
          << " area_fraction=" << tolerances.area_fraction
          << " grazing_fraction=" << tolerances.grazing_fraction
          << " fluid_zero_fraction=" << tolerances.fluid_zero_fraction
          << " target_partition_fraction="
          << tolerances.target_partition_fraction
          << " binary_convexity_roundoff_factor="
          << tolerances.binary_convexity_roundoff_factor;
  amrex::Print() << message.str() << '\n';
  return tolerances;
}

lbm3d::SpongeDefinition
ReadSpongeDefinition(amrex::Box const& domain,
                     lbm3d::BoundaryConditions const& boundary) {
  lbm3d::SpongeDefinition definition;
  std::array<std::array<int, 2>, 3> thicknesses{};
  for (int axis = 0; axis < 3; ++axis) {
    for (int side = 0; side < 2; ++side) {
      std::string const face =
          std::string(1, "xyz"[axis]) + (side == 0 ? "_min" : "_max");
      amrex::ParmParse face_pp("sponge." + face);
      int thickness = 0;
      amrex::Real maximum_strength = 0.15;
      face_pp.query("thickness_cells", thickness);
      face_pp.query("maximum_strength", maximum_strength);
      AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
          thickness >= 0 && thickness < domain.length(axis),
          "sponge." + face +
              ".thickness_cells must be nonnegative and "
              "smaller than the level-0 domain length.");
      thicknesses[axis][side] = thickness;
      if (thickness == 0) {
        continue;
      }
      auto const face_boundary =
          side == 0 ? boundary.lo[axis] : boundary.hi[axis];
      bool const open_face =
          axis == 0 ? face_boundary ==
                          (side == 0 ? lbm3d::BoundaryCondition::VelocityInlet
                                     : lbm3d::BoundaryCondition::DensityOutlet)
                    : face_boundary == lbm3d::BoundaryCondition::FarField;
      AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
          open_face,
          "sponge." + face + " requires an open boundary on that face.");
      amrex::Box cells = domain;
      if (side == 0) {
        cells.setBig(axis, domain.smallEnd(axis) + thickness - 1);
      } else {
        cells.setSmall(axis, domain.bigEnd(axis) - thickness + 1);
      }
      definition.regions.push_back({cells, axis, side == 1, maximum_strength});
    }
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
        thicknesses[axis][0] + thicknesses[axis][1] < domain.length(axis),
        "Opposite sponge thicknesses must leave an interior level-0 cell.");
  }
  AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
      definition.regions.empty() ||
          lbm3d::SpongeDefinitionValid(definition, domain),
      "Active sponge maximum_strength values must be finite and positive.");
  return definition;
}

} // namespace

int main(int argc, char* argv[]) {
  int mpi_thread_level = MPI_THREAD_SINGLE;
  int const init_status =
      MPI_Init_thread(&argc, &argv, MPI_THREAD_FUNNELED, &mpi_thread_level);
  if (init_status != MPI_SUCCESS) {
    std::fprintf(stderr, "MPI_Init_thread failed with code %d.\n", init_status);
    return 1;
  }
  if (mpi_thread_level < MPI_THREAD_FUNNELED) {
    std::fprintf(stderr, "LBM3D preprocessing needs MPI_THREAD_FUNNELED.\n");
    int const abort_status = MPI_Abort(MPI_COMM_WORLD, 1);
    std::fprintf(stderr, "MPI_Abort returned code %d.\n", abort_status);
    return 1;
  }
  lbm3d::input::InputSession session(argc, argv,
                                     lbm3d::input::Stage::Preprocess);
  std::string directory;
  try {
    unsigned const geometry_workers = lbm3d::preprocess::GeometryWorkerCount();
    amrex::ParmParse package_pp("package");
    package_pp.get("path", directory);
    int vismf_noutfiles = amrex::VisMF::GetNOutFiles();
    package_pp.query("vismf_noutfiles", vismf_noutfiles);
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
        vismf_noutfiles > 0, "package.vismf_noutfiles must be positive.");
    amrex::VisMF::SetNOutFiles(vismf_noutfiles);
    amrex::Print() << "CASE PACKAGE vismf_noutfiles="
                   << amrex::VisMF::GetNOutFiles() << '\n';
    int surfel_write_threads = static_cast<int>(std::min(4u, geometry_workers));
    package_pp.query("surfel_write_threads", surfel_write_threads);
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
        surfel_write_threads >= 1 &&
            surfel_write_threads <= static_cast<int>(geometry_workers),
        "package.surfel_write_threads must be 1..available host threads "
        "per rank.");
    std::string kind;
    amrex::ParmParse("case").get("kind", kind);
    lbm3d::PreprocessCase preprocess_case;
    if (kind == "uniform") {
      preprocess_case = lbm3d::MakeUniformCase();
#if LBM_HAS_BENCHMARK_CASES
    } else if (kind == "tgv") {
      preprocess_case = tgv3d::MakePreprocessCase();
    } else if (kind == "square_duct") {
      preprocess_case = square_duct::MakePreprocessCase();
    } else if (kind == "sphere_static") {
      preprocess_case = sphere3d::MakePreprocessCase();
#endif
    } else {
#if LBM_HAS_BENCHMARK_CASES
      amrex::Abort(
          "case.kind supports uniform, tgv, square_duct or sphere_static.");
#else
      amrex::Abort("case.kind supports uniform.");
#endif
    }
    std::string stl_file;
    bool const has_stl_surface =
        amrex::ParmParse("surface").query("stl_file", stl_file);
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(!preprocess_case.requires_stl_surface ||
                                         has_stl_surface,
                                     "This case requires surface.stl_file.");
    auto const surfel_tolerances = has_stl_surface
                                       ? ReadSurfelTolerances()
                                       : lbm3d::preprocess::SurfelTolerances{};
    lbm3d::preprocess::InitialGrid grid;
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(grid.IsSingleLevel(),
                                     "Case packages support amr.max_level=0.");
    for (int d = 0; d < 3; ++d) {
      bool const periodic =
          preprocess_case.boundary.lo[d] == lbm3d::BoundaryCondition::Periodic;
      AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
          periodic == (preprocess_case.boundary.hi[d] ==
                       lbm3d::BoundaryCondition::Periodic) &&
              periodic == grid.Geom(0).isPeriodic(d),
          "Case boundary must match geometry.is_periodic.");
    }
    amrex::ParmParse refinement_pp("refinement");
    int n_levels = 1;
    refinement_pp.query("n_levels", n_levels);
    std::string layout_file;
    bool const sparse_layout = refinement_pp.query("layout_file", layout_file);
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
        n_levels >= 1 && n_levels <= 17,
        "refinement.n_levels must be between 1 and 17.");
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
        !sparse_layout || n_levels > 1,
        "refinement.layout_file requires multiple levels.");
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
        !has_stl_surface || (sparse_layout && n_levels > 1),
        "STL Surfels require a sparse refined layout and V13 reflected "
        "transport.");
    if (!sparse_layout) {
      grid.Build();
    }
    auto const sponge =
        ReadSpongeDefinition(grid.Geom(0).Domain(), preprocess_case.boundary);
    if (session.Enabled()) {
      AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
          lbm3d::BoundaryLayoutValid(preprocess_case.boundary,
                                     grid.Geom(0).Domain(), grid.Boxes()),
          "x boundary blocks need at least two cells. Increase "
          "grid.max_block_size_cells or adjust grid.blocking_factors.");
      session.Report("# grid blocks=" + std::to_string(grid.Boxes().size()) +
                     " workers_per_rank=" + std::to_string(geometry_workers));
    }
    if (session.CheckOnly()) {
      session.Report("# CONFIG_OK preprocess");
    } else if (n_levels > 1) {
      auto const& force = preprocess_case.uniform_body_force;
      AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
          force.x == 0.0 && force.y == 0.0 && force.z == 0.0,
          "Fixed refinement currently requires zero body force.");
      auto refined_levels = lbm3d::preprocess::ConfigureRefinedGrid(
          grid, n_levels, sparse_layout, layout_file);
      std::optional<lbm3d::preprocess::RoutedConvexSurface> surface;
      if (has_stl_surface) {
        surface.emplace(lbm3d::preprocess::PrepareRoutedSurface(
            stl_file, preprocess_case.expected_stl_triangle_count, grid,
            refined_levels, surfel_tolerances));
      }
      lbm3d::RefinedSurfelFill fill_surfels;
      if (surface) {
        fill_surfels = [&](int, amrex::BoxArray const& boxes,
                           amrex::DistributionMapping const& mapping,
                           amrex::Geometry const& level_geometry,
                           amrex::BoxArray const* covered_by_child) {
          if (covered_by_child != nullptr) {
            return lbm3d::preprocess::BuildConvexFluidBoxData(
                boxes, mapping, level_geometry, *surface, *covered_by_child,
                geometry_workers, surfel_tolerances);
          }
          return lbm3d::preprocess::BuildConvexSurfelBoxData(
              boxes, mapping, level_geometry, *surface, geometry_workers,
              surfel_tolerances);
        };
      }
      lbm3d::RefinedTransportWrite write_transport;
      if (surface) {
        write_transport = [&](int level, std::string const& package_directory,
                              amrex::Geometry const& level_geometry,
                              amrex::BoxArray const& boxes,
                              amrex::DistributionMapping const& mapping) {
          lbm3d::preprocess::WriteConvexReflectedTransportBoxes(
              package_directory, level, boxes, mapping, level_geometry,
              *surface, geometry_workers, surfel_tolerances);
        };
      }
      lbm3d::WriteRefinedCasePackage(
          directory, grid.Geom(0), grid.Boxes(), grid.Mapping(), refined_levels,
          [&](int, amrex::MultiFab& macros,
              amrex::Geometry const& level_geometry) {
            FillInitialMacros(macros, level_geometry, preprocess_case);
          },
          preprocess_case.boundary, preprocess_case.uniform_body_force,
          grid.blockingFactor(0), grid.effectiveMaxGridSize(0), fill_surfels,
          sparse_layout, write_transport,
          static_cast<unsigned>(surfel_write_threads), sponge);
    } else {
      amrex::MultiFab macro_field(grid.Boxes(), grid.Mapping(), 4, 0);
      FillInitialMacros(macro_field, grid.Geom(0), preprocess_case);
      lbm3d::WriteCasePackage(
          directory, grid.Geom(0), macro_field, preprocess_case.boundary,
          preprocess_case.uniform_body_force, grid.blockingFactor(0),
          grid.effectiveMaxGridSize(0), sponge);
    }
    if (!session.CheckOnly()) {
      amrex::Print() << "CASE PACKAGE written=" << directory << '\n';
      session.Report("# completed package=" + directory);
    }
  } catch (std::exception const& error) {
    amrex::Abort("LBM3D preprocess rank " +
                 std::to_string(amrex::ParallelDescriptor::MyProc()) +
                 " failed while writing package '" + directory + "': " +
                 error.what() + ". Check the package path and case inputs.");
  }
  amrex::Finalize();
  int const finalize_status = MPI_Finalize();
  if (finalize_status != MPI_SUCCESS) {
    std::fprintf(stderr, "MPI_Finalize failed with code %d.\n",
                 finalize_status);
    return 1;
  }
  return 0;
}
