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

#include <array>
#include <string>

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
    amrex::MultiFab macro_field(grid.Boxes(), grid.Mapping(), 4, 0);
    lbm3d::InitialMacroWriter writer(macro_field, grid.Geom(0));
    preprocess_case.initial_condition(writer);
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(writer.IsFilled(),
                                     "Case must fill its initial macro field.");
    amrex::ParmParse refinement_pp("refinement");
    amrex::Vector<int> coarse_lo;
    amrex::Vector<int> coarse_hi;
    bool const refined = refinement_pp.queryarr("coarse_lo", coarse_lo);
    bool const has_coarse_hi = refinement_pp.queryarr("coarse_hi", coarse_hi);
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
        refined == has_coarse_hi,
        "refinement.coarse_lo and refinement.coarse_hi must be set together.");
    if (refined) {
      AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
          coarse_lo.size() == 3 && coarse_hi.size() == 3 &&
              !preprocess_case.surface_triangles,
          "Fixed refinement requires three coarse_lo/coarse_hi indices and "
          "currently excludes Surfel geometry.");
      amrex::Box coarse_region(amrex::IntVect(AMREX_D_DECL(
                                   coarse_lo[0], coarse_lo[1], coarse_lo[2])),
                               amrex::IntVect(AMREX_D_DECL(
                                   coarse_hi[0], coarse_hi[1], coarse_hi[2])));
      amrex::Box const interior = amrex::grow(grid.Geom(0).Domain(), -2);
      AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
          coarse_region.ok() && interior.contains(coarse_region),
          "The fixed refined region must stay two coarse cells inside the "
          "physical domain.");
      amrex::BoxArray fine_boxes(amrex::refine(coarse_region, 2));
      fine_boxes.maxSize(grid.effectiveMaxGridSize(0));
      amrex::DistributionMapping fine_mapping(fine_boxes);
      std::array<amrex::Real, 3> prob_lo;
      std::array<amrex::Real, 3> prob_hi;
      amrex::Array<int, 3> periodic{};
      for (int d = 0; d < 3; ++d) {
        prob_lo[d] = grid.Geom(0).ProbLo(d);
        prob_hi[d] = grid.Geom(0).ProbHi(d);
        periodic[d] = grid.Geom(0).isPeriodic(d);
      }
      amrex::Geometry fine_geometry(amrex::refine(grid.Geom(0).Domain(), 2),
                                    amrex::RealBox(prob_lo, prob_hi), 0,
                                    periodic);
      amrex::MultiFab fine_macros(fine_boxes, fine_mapping, 4, 0);
      lbm3d::InitialMacroWriter fine_writer(fine_macros, fine_geometry);
      preprocess_case.initial_condition(fine_writer);
      AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
          fine_writer.IsFilled(),
          "Case must fill its fine initial macro field.");
      lbm3d::WriteRefinedCasePackage(
          directory, grid.Geom(0), macro_field, fine_macros, coarse_region,
          preprocess_case.boundary, preprocess_case.uniform_body_force,
          grid.blockingFactor(0), grid.effectiveMaxGridSize(0), save_mapping);
    } else if (preprocess_case.surface_triangles) {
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
    amrex::Print() << "CASE PACKAGE written=" << directory << '\n';
  }
  amrex::Finalize();
  return 0;
}
