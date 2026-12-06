#include "CasePackage.H"
#include "MemoryInputBuffer.H"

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
#include <AMReX_AmrMesh.H>
#include <AMReX_BoxList.H>
#include <AMReX_ParmParse.H>
#include <AMReX_ParallelDescriptor.H>
#include <AMReX_Print.H>
#include <AMReX_VisMF.H>

#include <mpi.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdint>
#include <iomanip>
#include <istream>
#include <limits>
#include <numeric>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

namespace {

class InitialGrid : public amrex::AmrMesh {
public:
  bool IsSingleLevel() const { return max_level == 0; }
  void Build() { MakeNewGrids(0.0); }
  amrex::BoxArray const& Boxes() const { return m_boxes; }
  amrex::DistributionMapping const& Mapping() const { return m_mapping; }

private:
  void
  MakeNewLevelFromScratch(int, amrex::Real, amrex::BoxArray const& boxes,
                          amrex::DistributionMapping const& mapping) override {
    m_boxes = boxes;
    m_mapping = mapping;
  }

  amrex::BoxArray m_boxes;
  amrex::DistributionMapping m_mapping;
};

bool CanRefineByTwo(amrex::Box const& box) {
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

bool SameBoxes(amrex::BoxArray const& left, amrex::BoxArray const& right) {
  if (left.size() != right.size()) {
    return false;
  }
  std::vector<int> first(left.size());
  std::vector<int> second(right.size());
  std::iota(first.begin(), first.end(), 0);
  std::iota(second.begin(), second.end(), 0);
  auto less = [](amrex::Box const& a, amrex::Box const& b) {
    for (int d = 0; d < 3; ++d) {
      if (a.smallEnd(d) != b.smallEnd(d)) {
        return a.smallEnd(d) < b.smallEnd(d);
      }
      if (a.bigEnd(d) != b.bigEnd(d)) {
        return a.bigEnd(d) < b.bigEnd(d);
      }
    }
    return false;
  };
  std::sort(first.begin(), first.end(),
            [&](int a, int b) { return less(left[a], left[b]); });
  std::sort(second.begin(), second.end(),
            [&](int a, int b) { return less(right[a], right[b]); });
  for (std::size_t index = 0; index < first.size(); ++index) {
    if (left[first[index]] != right[second[index]]) {
      return false;
    }
  }
  return true;
}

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

std::vector<amrex::BoxArray> ReadSparseLayout(std::string const& path,
                                              int n_levels,
                                              amrex::BoxArray const& base_boxes,
                                              amrex::Box const& base_domain) {
  std::vector<amrex::Vector<amrex::Box>> listed(n_levels);
  {
    amrex::Vector<char> buffer;
    amrex::ParallelDescriptor::ReadAndBcastFile(path, buffer);
    lbm3d::case_io::MemoryInputBuffer input_buffer(buffer.data(),
                                                   buffer.size() - 1);
    std::istream input(&input_buffer);
    std::string magic;
    int level_count = 0;
    int box_count = 0;
    input >> magic >> level_count >> box_count;
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
        magic == "LBM3D_REFINEMENT_LAYOUT_V1" && level_count == n_levels &&
            box_count > 0,
        "Sparse layout must declare the configured level count and boxes.");
    for (int index = 0; index < box_count; ++index) {
      int level = -1;
      int lo[3]{};
      int hi[3]{};
      input >> level >> lo[0] >> lo[1] >> lo[2] >> hi[0] >> hi[1] >> hi[2];
      AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
          !input.fail() && level >= 0 && level < n_levels && lo[0] < hi[0] &&
              lo[1] < hi[1] && lo[2] < hi[2],
          "Sparse layout has an invalid half-open box record.");
      listed[level].emplace_back(
          amrex::IntVect(AMREX_D_DECL(lo[0], lo[1], lo[2])),
          amrex::IntVect(AMREX_D_DECL(hi[0] - 1, hi[1] - 1, hi[2] - 1)));
    }
    std::string trailing;
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
        !(input >> trailing),
        "Sparse layout contains more boxes than its declared count.");
  }
  std::vector<amrex::BoxArray> levels;
  levels.reserve(n_levels);
  amrex::Box domain = base_domain;
  for (int level = 0; level < n_levels; ++level) {
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(!listed[level].empty(),
                                     "Sparse layout has an empty level.");
    amrex::BoxArray boxes{amrex::BoxList(std::move(listed[level]))};
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
        boxes.isDisjoint() && domain.contains(boxes.minimalBox()),
        "Sparse layout boxes must be disjoint and inside their level domain.");
    levels.push_back(std::move(boxes));
    if (level + 1 < n_levels) {
      AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
          CanRefineByTwo(domain),
          "Sparse level domain exceeds AMReX index or point-count range.");
      domain.refine(2);
    }
  }
  AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
      SameBoxes(levels.front(), base_boxes),
      "Sparse layout level 0 boxes must match the AMReX base grid; set "
      "amr.max_grid_size to the layout's level-0 box size.");
  return levels;
}

void ValidateSurfaceInsideFinestPatch(
    std::vector<lbm3d::preprocess::SurfaceTriangle> const& triangles,
    amrex::Geometry const& fine_geometry, amrex::Box const& fine_patch,
    amrex::Geometry const& coarse_geometry,
    lbm3d::BoundaryConditions const& boundary) {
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
        double const lower =
            fine_geometry.ProbLo(d) +
            (fine_patch.smallEnd(d) - fine_geometry.Domain().smallEnd(d) + 2) *
                fine_geometry.CellSize(d);
        double const upper =
            fine_geometry.ProbLo(d) +
            (fine_patch.bigEnd(d) - fine_geometry.Domain().smallEnd(d) - 1) *
                fine_geometry.CellSize(d);
        AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
            vertex[d] > lower && vertex[d] < upper,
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
  MPI_Init_thread(&argc, &argv, MPI_THREAD_FUNNELED, &mpi_thread_level);
  if (mpi_thread_level < MPI_THREAD_FUNNELED) {
    std::fprintf(stderr, "LBM3D preprocessing needs MPI_THREAD_FUNNELED.\n");
    MPI_Abort(MPI_COMM_WORLD, 1);
  }
  amrex::Initialize(argc, argv);
  unsigned const geometry_workers = lbm3d::preprocess::GeometryWorkerCount();
  {
    amrex::ParmParse package_pp("package");
    std::string directory;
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
    InitialGrid grid;
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(grid.IsSingleLevel(),
                                     "Case packages support amr.max_level=0.");
    grid.Build();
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
    if (n_levels > 1) {
      auto const& force = preprocess_case.uniform_body_force;
      AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
          force.x == 0.0 && force.y == 0.0 && force.z == 0.0,
          "Fixed refinement currently requires zero body force.");
      std::vector<lbm3d::RefinedLevelInput> refined_levels;
      refined_levels.reserve(n_levels - 1);
      if (sparse_layout) {
        auto layouts = ReadSparseLayout(layout_file, n_levels, grid.Boxes(),
                                        grid.Geom(0).Domain());
        for (int level = 1; level < n_levels; ++level) {
          amrex::BoxArray fine_boxes = std::move(layouts[level]);
          amrex::Box const coarse_region =
              amrex::coarsen(fine_boxes, 2).minimalBox();
          amrex::DistributionMapping fine_mapping(fine_boxes);
          refined_levels.push_back(
              {coarse_region, std::move(fine_boxes), std::move(fine_mapping)});
        }
      } else {
        amrex::Box parent_region = grid.Geom(0).Domain();
        amrex::Box level_domain = parent_region;
        for (int level = 1; level < n_levels; ++level) {
          amrex::ParmParse level_pp("refinement.level" + std::to_string(level));
          amrex::Vector<int> coarse_lo;
          amrex::Vector<int> coarse_hi;
          bool const has_lo = level_pp.queryarr("coarse_lo", coarse_lo);
          bool const has_hi = level_pp.queryarr("coarse_hi", coarse_hi);
          AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
              has_lo && has_hi && coarse_lo.size() == 3 &&
                  coarse_hi.size() == 3,
              "Each refinement.levelN requires three coarse_lo and "
              "coarse_hi indices in its parent level.");
          amrex::Box coarse_region(
              amrex::IntVect(
                  AMREX_D_DECL(coarse_lo[0], coarse_lo[1], coarse_lo[2])),
              amrex::IntVect(
                  AMREX_D_DECL(coarse_hi[0], coarse_hi[1], coarse_hi[2])));
          AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
              coarse_region.ok() && CanRefineByTwo(coarse_region) &&
                  amrex::grow(parent_region, -2).contains(coarse_region),
              "Each refined region must fit integer index and point-count "
              "ranges and stay two parent cells inside its parent coverage.");
          amrex::IntVect coarse_max = grid.effectiveMaxGridSize(0);
          for (int d = 0; d < 3; ++d) {
            coarse_max[d] = std::max(1, coarse_max[d] / 2);
          }
          amrex::BoxArray fine_boxes(coarse_region);
          fine_boxes.maxSize(coarse_max);
          fine_boxes.refine(2);
          amrex::DistributionMapping fine_mapping(fine_boxes);
          refined_levels.push_back(
              {coarse_region, std::move(fine_boxes), std::move(fine_mapping)});
          parent_region = amrex::refine(coarse_region, 2);
          AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
              CanRefineByTwo(level_domain),
              "Refined level geometry exceeds AMReX index or point-count "
              "range.");
          level_domain.refine(2);
        }
      }
      lbm3d::RefinedSurfelFill fill_surfels;
      if (preprocess_case.surface_triangles) {
        fill_surfels = [&](int, amrex::BoxArray const& boxes,
                           amrex::DistributionMapping const& mapping,
                           amrex::Geometry const& level_geometry,
                           amrex::BoxArray const* covered_by_child) {
          auto triangles = preprocess_case.surface_triangles(level_geometry);
          if (covered_by_child != nullptr) {
            return lbm3d::preprocess::BuildConvexFluidBoxData(
                boxes, mapping, level_geometry, triangles, *covered_by_child,
                geometry_workers, surfel_tolerances);
          }
          if (!sparse_layout) {
            ValidateSurfaceInsideFinestPatch(triangles, level_geometry,
                                             boxes.minimalBox(), grid.Geom(0),
                                             preprocess_case.boundary);
          }
          return lbm3d::preprocess::BuildConvexSurfelBoxData(
              boxes, mapping, level_geometry, triangles, geometry_workers,
              surfel_tolerances);
        };
      }
      lbm3d::RefinedTransportWrite write_transport;
      if (reflected_transport) {
        write_transport = [&](int level, std::string const& package_directory,
                              amrex::Geometry const& level_geometry,
                              amrex::BoxArray const& boxes,
                              amrex::DistributionMapping const& mapping) {
          auto triangles = preprocess_case.surface_triangles(level_geometry);
          lbm3d::preprocess::WriteConvexReflectedTransportBoxes(
              package_directory, level, boxes, mapping, level_geometry,
              grid.Geom(0), preprocess_case.boundary.inlet_sponge_width_cells,
              preprocess_case.boundary.outlet_sponge_width_cells, triangles,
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
      if (preprocess_case.surface_triangles) {
        auto triangles = preprocess_case.surface_triangles(grid.Geom(0));
        auto local_surfels = lbm3d::preprocess::BuildConvexSurfelBoxData(
            grid.Boxes(), grid.Mapping(), grid.Geom(0), triangles,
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
  }
  amrex::Finalize();
  MPI_Finalize();
  return 0;
}
