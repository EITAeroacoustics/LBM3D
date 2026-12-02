#include "CasePackage.H"

#include <SquareDuctCase.H>
#include <TGVCase.H>
#include <InitialStateWriter.H>
#include <SolverInput.H>

#include <AMReX.H>
#include <AMReX_AmrMesh.H>
#include <AMReX_Gpu.H>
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
  MakeNewLevelFromScratch(int lev, amrex::Real, amrex::BoxArray const& boxes,
                          amrex::DistributionMapping const& mapping) override {
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(lev == 0,
                                     "Case packages support one grid level.");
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
    lbm3d::CaseDefinition case_definition;
    if (kind == "tgv") {
      case_definition = tgv3d::MakeCaseDefinition();
    } else if (kind == "square_duct") {
      case_definition = square_duct::MakeCaseDefinition();
    } else {
      amrex::Abort("case.kind supports tgv or square_duct.");
    }

    InitialGrid grid;
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(grid.IsSingleLevel(),
                                     "Case packages support amr.max_level=0.");
    grid.Build();
    for (int d = 0; d < 3; ++d) {
      bool const periodic =
          case_definition.boundary.lo[d] == lbm3d::BoundaryCondition::Periodic;
      AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
          periodic == (case_definition.boundary.hi[d] ==
                       lbm3d::BoundaryCondition::Periodic) &&
              periodic == grid.Geom(0).isPeriodic(d),
          "Case boundary must match geometry.is_periodic.");
    }
    amrex::MultiFab macro_field(grid.Boxes(), grid.Mapping(), 4, 0);
    lbm3d::InitialStateWriter writer(macro_field, grid.Geom(0));
    case_definition.initial_condition(writer);
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(writer.IsFilled(),
                                     "Case must fill its initial macro field.");
    amrex::Gpu::streamSynchronize();
    auto const parameters = lbm3d::ReadSolverParameters();
    lbm3d::WriteCasePackage(
        directory, grid.Geom(0), macro_field, case_definition, parameters.nu,
        grid.blockingFactor(0), grid.effectiveMaxGridSize(0), save_mapping);
    amrex::Print() << "CASE PACKAGE written=" << directory << '\n';
  }
  amrex::Finalize();
  return 0;
}
