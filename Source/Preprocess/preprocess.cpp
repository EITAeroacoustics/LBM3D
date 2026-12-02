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
    amrex::Print() << "CASE PACKAGE written=" << directory << '\n';
  }
  amrex::Finalize();
  return 0;
}
