#include "CasePackage.H"

#include <InitialMacroWriter.H>
#include <SurfelPackageWriter.H>
#include <UniformCase.H>

#if LBM_HAS_BENCHMARK_CASES
#include <SphereCase.H>
#include <SquareDuctCase.H>
#include <TGVCase.H>
#endif

#include <AMReX.H>
#include <AMReX_AmrMesh.H>
#include <AMReX_ParmParse.H>
#include <AMReX_Print.H>

#include <algorithm>
#include <cstdint>
#include <limits>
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

void ValidateSurfaceInsideFinestPatch(
    std::vector<lbm3d::preprocess::SurfaceTriangle> const& triangles,
    amrex::Geometry const& fine_geometry, amrex::Box const& fine_patch,
    amrex::Geometry const& coarse_geometry,
    lbm3d::BoundaryConditions const& boundary) {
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
      if (boundary.sponge_width_cells > 0) {
        double const physical_width =
            (boundary.sponge_width_cells + 1) * coarse_geometry.CellSize(0);
        AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
            vertex[0] > coarse_geometry.ProbLo(0) + physical_width &&
                vertex[0] < coarse_geometry.ProbHi(0) - physical_width,
            "Surfel surface must stay outside the level-0 open-boundary "
            "sponge layers.");
      }
    }
  }
}

} // namespace

int main(int argc, char* argv[]) {
  amrex::Initialize(argc, argv);
  {
    amrex::ParmParse package_pp("package");
    std::string directory;
    package_pp.get("path", directory);
    bool save_mapping = true;
    package_pp.query("save_mapping", save_mapping);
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
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
        n_levels >= 1 && n_levels <= 17,
        "refinement.n_levels must be between 1 and 17.");
    if (n_levels > 1) {
      auto const& force = preprocess_case.uniform_body_force;
      AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
          force.x == 0.0 && force.y == 0.0 && force.z == 0.0,
          "Fixed refinement currently requires zero body force.");
      std::vector<lbm3d::RefinedLevelInput> refined_levels;
      refined_levels.reserve(n_levels - 1);
      amrex::Box parent_region = grid.Geom(0).Domain();
      amrex::Box level_domain = parent_region;
      for (int level = 1; level < n_levels; ++level) {
        amrex::ParmParse level_pp("refinement.level" + std::to_string(level));
        amrex::Vector<int> coarse_lo;
        amrex::Vector<int> coarse_hi;
        bool const has_lo = level_pp.queryarr("coarse_lo", coarse_lo);
        bool const has_hi = level_pp.queryarr("coarse_hi", coarse_hi);
        AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
            has_lo && has_hi && coarse_lo.size() == 3 && coarse_hi.size() == 3,
            "Each refinement.levelN requires three coarse_lo and coarse_hi "
            "indices in its parent level.");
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
            "Refined level geometry exceeds AMReX index or point-count range.");
        level_domain.refine(2);
      }
      lbm3d::RefinedSurfelFill fill_surfels;
      if (preprocess_case.surface_triangles) {
        fill_surfels = [&](amrex::MultiFab const& macros,
                           amrex::Geometry const& level_geometry) {
          auto triangles = preprocess_case.surface_triangles(level_geometry);
          ValidateSurfaceInsideFinestPatch(
              triangles, level_geometry, macros.boxArray().minimalBox(),
              grid.Geom(0), preprocess_case.boundary);
          return lbm3d::preprocess::BuildConvexSurfelBoxData(
              macros, level_geometry, triangles);
        };
      }
      lbm3d::WriteRefinedCasePackage(
          directory, grid.Geom(0), grid.Boxes(), grid.Mapping(), refined_levels,
          [&](int, amrex::MultiFab& macros,
              amrex::Geometry const& level_geometry) {
            lbm3d::InitialMacroWriter writer(macros, level_geometry);
            preprocess_case.initial_condition(writer);
            AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
                writer.IsFilled(),
                "Case must fill every initial macro field exactly once.");
          },
          preprocess_case.boundary, preprocess_case.uniform_body_force,
          grid.blockingFactor(0), grid.effectiveMaxGridSize(0), save_mapping,
          fill_surfels);
    } else {
      amrex::MultiFab macro_field(grid.Boxes(), grid.Mapping(), 4, 0);
      lbm3d::InitialMacroWriter writer(macro_field, grid.Geom(0));
      preprocess_case.initial_condition(writer);
      AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
          writer.IsFilled(), "Case must fill its initial macro field.");
      if (preprocess_case.surface_triangles) {
        auto triangles = preprocess_case.surface_triangles(grid.Geom(0));
        auto local_surfels = lbm3d::preprocess::BuildConvexSurfelBoxData(
            macro_field, grid.Geom(0), triangles);
        lbm3d::WriteSurfelCasePackage(
            directory, grid.Geom(0), macro_field, preprocess_case.boundary,
            preprocess_case.uniform_body_force, grid.blockingFactor(0),
            grid.effectiveMaxGridSize(0), save_mapping, local_surfels);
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
  return 0;
}
