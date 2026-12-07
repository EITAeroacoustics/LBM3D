#include "CasePackageWriter.H"
#include "PreprocessGrid.H"

#include <InitialMacroWriter.H>
#include <ParallelGeometry.H>
#include <ReflectedTransportWriter.H>
#include <SurfelPackageWriter.H>
#include <UniformCase.H>

#if LBM_HAS_BENCHMARK_CASES
#include <SphereCase.H>
#include <SquareDuctCase.H>
#include <TGVCase.H>
#endif

#include <AMReX.H>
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
  CheckSurfelTolerance("clipping_fraction", tolerances.clipping_fraction, 0.5);
  CheckSurfelTolerance("area_fraction", tolerances.area_fraction, 1.0);
  CheckSurfelTolerance("grazing_fraction", tolerances.grazing_fraction, 1.0);
  CheckSurfelTolerance("fluid_zero_fraction", tolerances.fluid_zero_fraction,
                       0.5);
  CheckSurfelTolerance("target_partition_fraction",
                       tolerances.target_partition_fraction, 1.0);
  std::ostringstream message;
  message << std::setprecision(17) << "SURFEL_TOLERANCES clipping_fraction="
          << tolerances.clipping_fraction
          << " area_fraction=" << tolerances.area_fraction
          << " grazing_fraction=" << tolerances.grazing_fraction
          << " fluid_zero_fraction=" << tolerances.fluid_zero_fraction
          << " target_partition_fraction="
          << tolerances.target_partition_fraction;
  amrex::Print() << message.str() << '\n';
  return tolerances;
}

void ValidateSurfaceInsideFinestPatch(
    std::vector<lbm3d::preprocess::SurfaceTriangle> const& triangles,
    amrex::Geometry const& fine_geometry, amrex::Box const& fine_patch,
    amrex::Geometry const& coarse_geometry,
    lbm3d::BoundaryConditions const& boundary) {
  std::array<double, 3> patch_lower;
  std::array<double, 3> patch_upper;
  for (int d = 0; d < 3; ++d) {
    patch_lower[d] =
        fine_geometry.ProbLo(d) +
        (fine_patch.smallEnd(d) - fine_geometry.Domain().smallEnd(d) + 2) *
            fine_geometry.CellSize(d);
    patch_upper[d] =
        fine_geometry.ProbLo(d) +
        (fine_patch.bigEnd(d) - fine_geometry.Domain().smallEnd(d) - 1) *
            fine_geometry.CellSize(d);
  }
  double const inlet_width = (boundary.inlet_sponge_width_cells > 0
                                  ? boundary.inlet_sponge_width_cells + 1
                                  : 0) *
                             coarse_geometry.CellSize(0);
  double const outlet_width = (boundary.outlet_sponge_width_cells > 0
                                   ? boundary.outlet_sponge_width_cells + 1
                                   : 0) *
                              coarse_geometry.CellSize(0);
  for (auto const& triangle : triangles) {
    for (auto const& vertex : triangle.geometry.vertices) {
      for (int d = 0; d < 3; ++d) {
        AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
            vertex[d] > patch_lower[d] && vertex[d] < patch_upper[d],
            "Surfel surface needs two finest-level cells before every "
            "refined-patch edge.");
      }
      if (inlet_width > 0.0 || outlet_width > 0.0) {
        AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
            vertex[0] > coarse_geometry.ProbLo(0) + inlet_width &&
                vertex[0] < coarse_geometry.ProbHi(0) - outlet_width,
            "Surfel surface must stay outside the level-0 open-boundary "
            "sponge layers.");
      }
    }
  }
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
  amrex::Initialize(argc, argv);
  std::string directory;
  try {
    unsigned const geometry_workers = lbm3d::preprocess::GeometryWorkerCount();
    amrex::ParmParse package_pp("package");
    package_pp.get("path", directory);
    bool save_mapping = false;
    package_pp.query("save_mapping", save_mapping);
    int vismf_noutfiles = amrex::VisMF::GetNOutFiles();
    package_pp.query("vismf_noutfiles", vismf_noutfiles);
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
        vismf_noutfiles > 0, "package.vismf_noutfiles must be positive.");
    amrex::VisMF::SetNOutFiles(vismf_noutfiles);
    amrex::Print() << "CASE PACKAGE vismf_noutfiles="
                   << amrex::VisMF::GetNOutFiles() << '\n';
    bool reflected_transport = false;
    package_pp.query("reflected_transport", reflected_transport);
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
    auto const surfel_tolerances = preprocess_case.surface_triangles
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
        !reflected_transport ||
            (kind == "sphere_static" && sparse_layout && n_levels > 1),
        "package.reflected_transport requires a sparse refined sphere case.");
    if (!sparse_layout) {
      grid.Build();
    }
    std::optional<lbm3d::preprocess::ClosedSurface> surface;
    if (preprocess_case.surface_triangles) {
      surface.emplace(preprocess_case.surface_triangles(grid.Geom(0)));
    }
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
        !reflected_transport || surface.has_value(),
        "Reflected transport requires case surface geometry.");
    if (n_levels > 1) {
      auto const& force = preprocess_case.uniform_body_force;
      AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
          force.x == 0.0 && force.y == 0.0 && force.z == 0.0,
          "Fixed refinement currently requires zero body force.");
      auto refined_levels = lbm3d::preprocess::ConfigureRefinedGrid(
          grid, n_levels, sparse_layout, layout_file);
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
          if (!sparse_layout) {
            ValidateSurfaceInsideFinestPatch(
                surface->Triangles(), level_geometry, boxes.minimalBox(),
                grid.Geom(0), preprocess_case.boundary);
          }
          return lbm3d::preprocess::BuildConvexSurfelBoxData(
              boxes, mapping, level_geometry, *surface, geometry_workers,
              surfel_tolerances);
        };
      }
      lbm3d::RefinedTransportWrite write_transport;
      if (reflected_transport) {
        write_transport = [&](int level, std::string const& package_directory,
                              amrex::Geometry const& level_geometry,
                              amrex::BoxArray const& boxes,
                              amrex::DistributionMapping const& mapping) {
          lbm3d::preprocess::WriteConvexReflectedTransportBoxes(
              package_directory, level, boxes, mapping, level_geometry,
              grid.Geom(0), preprocess_case.boundary.inlet_sponge_width_cells,
              preprocess_case.boundary.outlet_sponge_width_cells, *surface,
              geometry_workers, surfel_tolerances);
        };
      }
      lbm3d::WriteRefinedCasePackage(
          directory, grid.Geom(0), grid.Boxes(), grid.Mapping(), refined_levels,
          [&](int, amrex::MultiFab& macros,
              amrex::Geometry const& level_geometry) {
            FillInitialMacros(macros, level_geometry, preprocess_case);
          },
          preprocess_case.boundary, preprocess_case.uniform_body_force,
          grid.blockingFactor(0), grid.effectiveMaxGridSize(0), save_mapping,
          fill_surfels, sparse_layout, write_transport,
          preprocess_case.write_split_sponge_widths,
          static_cast<unsigned>(surfel_write_threads));
    } else {
      amrex::MultiFab macro_field(grid.Boxes(), grid.Mapping(), 4, 0);
      FillInitialMacros(macro_field, grid.Geom(0), preprocess_case);
      if (surface) {
        auto local_surfels = lbm3d::preprocess::BuildConvexSurfelBoxData(
            grid.Boxes(), grid.Mapping(), grid.Geom(0), *surface,
            geometry_workers, surfel_tolerances);
        lbm3d::WriteSurfelCasePackage(
            directory, grid.Geom(0), macro_field, preprocess_case.boundary,
            preprocess_case.uniform_body_force, grid.blockingFactor(0),
            grid.effectiveMaxGridSize(0), save_mapping, local_surfels,
            static_cast<unsigned>(surfel_write_threads));
      } else {
        lbm3d::WriteCasePackage(
            directory, grid.Geom(0), macro_field, preprocess_case.boundary,
            preprocess_case.uniform_body_force, grid.blockingFactor(0),
            grid.effectiveMaxGridSize(0), save_mapping);
      }
    }
    amrex::Print() << "CASE PACKAGE written=" << directory << '\n';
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
