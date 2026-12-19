#include <AMReX.H>
#include <AMReX_MultiFab.H>
#include <AMReX_ParReduce.H>
#include <AMReX_ParallelDescriptor.H>
#include <AMReX_ParmParse.H>

#include <D3Q19.H>
#include <Distribution.H>
#include <GridLayout.H>
#include <InitialStateWriter.H>
#include <SingleLevelDriver.H>

#include <cstddef>
#include <memory>
#include <utility>

namespace {

lbm3d::CaseDefinition UniformCase() {
  lbm3d::CaseDefinition definition;
  definition.initial_condition = [](lbm3d::InitialStateWriter& writer) {
    writer.Fill([] AMREX_GPU_DEVICE(int, int, int) noexcept {
      return lbm3d::Moments{1.01, 0.0, 0.0, 0.0};
    });
  };
  return definition;
}

} // namespace

int main(int argc, char* argv[]) {
  amrex::Initialize(argc, argv);
  {
    constexpr int sponge_hi_x = 3;
    amrex::Box const domain(amrex::IntVect(0), amrex::IntVect(15));
    amrex::RealBox const bounds(0.0, 0.0, 0.0, 16.0, 16.0, 16.0);
    amrex::Array<int, 3> const periodic{1, 1, 1};
    amrex::Geometry const geometry(domain, bounds, 0, periodic);
    amrex::BoxArray const boxes(domain);
    amrex::DistributionMapping const mapping(boxes);
    lbm3d::SolverParameters parameters{0.06};
    parameters.max_step = 1;
    amrex::BoxArray const sponge_boxes(
        amrex::Box(amrex::IntVect(0), amrex::IntVect(sponge_hi_x, 15, 15)));

    amrex::ParmParse test_pp("test");
    bool nodal_grid = false;
    test_pp.query("nodal_grid", nodal_grid);
    if (nodal_grid) {
      auto const nodal_boxes = amrex::convert(boxes, amrex::IntVect(1, 0, 0));
      lbm3d::LBM3D rejected(
          parameters.nu, {}, UniformCase(), geometry,
          lbm3d::GridLayout{nodal_boxes,
                            amrex::DistributionMapping(nodal_boxes)});
      rejected.InitData();
    }

    auto sponge_case = UniformCase();
    bool rank_zero_sponge_only = false;
    test_pp.query("rank_zero_sponge_only", rank_zero_sponge_only);
    bool misowned_sponge = false;
    test_pp.query("misowned_sponge", misowned_sponge);
    bool nodal_sponge = false;
    test_pp.query("nodal_sponge", nodal_sponge);
    if (!rank_zero_sponge_only || amrex::ParallelDescriptor::MyProc() == 0) {
      int const owner =
          misowned_sponge
              ? (mapping[0] + 1) % amrex::ParallelDescriptor::NProcs()
              : mapping[0];
      amrex::BoxArray const strength_boxes =
          nodal_sponge ? amrex::convert(sponge_boxes, amrex::IntVect(1, 0, 0))
                       : sponge_boxes;
      auto coefficients = std::make_shared<amrex::MultiFab>(
          strength_boxes, amrex::DistributionMapping(amrex::Vector<int>{owner}),
          1, 0);
      coefficients->setVal(0.2);
      sponge_case.sponge_strength = std::move(coefficients);
      sponge_case.sponge_reference =
          lbm3d::SpongeReferenceState{1.0, {0.0, 0.0, 0.0}};
      bool invalid_reference_speed = false;
      test_pp.query("invalid_reference_speed", invalid_reference_speed);
      if (invalid_reference_speed) {
        sponge_case.sponge_reference->velocity[0] = 0.31;
      }
    }

    lbm3d::SingleLevelDriver plain(parameters, {}, UniformCase(), geometry,
                                   lbm3d::GridLayout{boxes, mapping});
    lbm3d::SingleLevelDriver absorbed(parameters, {}, std::move(sponge_case),
                                      geometry,
                                      lbm3d::GridLayout{boxes, mapping});
    plain.Run();
    absorbed.Run();

    auto const& plain_state = plain.Solver().DistributionState();
    auto const& absorbed_state = absorbed.Solver().DistributionState();
    auto const plain_values = plain_state.const_arrays();
    auto const absorbed_values = absorbed_state.const_arrays();
    auto const changed = amrex::ParReduce(
        amrex::TypeList<amrex::ReduceOpSum, amrex::ReduceOpSum>{},
        amrex::TypeList<amrex::Long, amrex::Long>{}, plain_state,
        amrex::IntVect(0),
        [=] AMREX_GPU_DEVICE(int box, int i, int j, int k) noexcept
            -> amrex::GpuTuple<amrex::Long, amrex::Long> {
          bool differs = false;
          for (int q = 0; q < lbm3d::d3q19::ndir; ++q) {
            differs |= plain_values[box](i, j, k, q) !=
                       absorbed_values[box](i, j, k, q);
          }
          return {i <= sponge_hi_x && differs ? amrex::Long(1) : amrex::Long(0),
                  i > sponge_hi_x && differs ? amrex::Long(1) : amrex::Long(0)};
        });
    amrex::Long affected = amrex::get<0>(changed);
    amrex::Long unaffected = amrex::get<1>(changed);
    amrex::ParallelDescriptor::ReduceLongSum(affected);
    amrex::ParallelDescriptor::ReduceLongSum(unaffected);
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
        affected > 0 && unaffected == 0,
        "Installed sparse sponge API must change only the selected AA cells.");
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
        absorbed.Solver().TotalMass() < plain.Solver().TotalMass(),
        "Installed sparse sponge must relax the denser state toward rho=1.");

    // A zero coefficient is allowed in a sparse field. It must preserve both
    // AA parities bit for bit relative to a case with no sponge field.
    auto zero_case = UniformCase();
    auto zero_coefficients = std::make_shared<amrex::MultiFab>(
        sponge_boxes,
        amrex::DistributionMapping(amrex::Vector<int>{mapping[0]}), 1, 0);
    zero_coefficients->setVal(0.0);
    zero_case.sponge_strength = std::move(zero_coefficients);
    zero_case.sponge_reference =
        lbm3d::SpongeReferenceState{1.0, {0.0, 0.0, 0.0}};
    parameters.max_step = 2;
    lbm3d::SingleLevelDriver plain_two_steps(parameters, {}, UniformCase(),
                                             geometry,
                                             lbm3d::GridLayout{boxes, mapping});
    lbm3d::SingleLevelDriver zero_two_steps(parameters, {},
                                            std::move(zero_case), geometry,
                                            lbm3d::GridLayout{boxes, mapping});
    plain_two_steps.Run();
    zero_two_steps.Run();
    auto const& plain_two_state = plain_two_steps.Solver().DistributionState();
    auto const plain_two_values = plain_two_state.const_arrays();
    auto const zero_two_values =
        zero_two_steps.Solver().DistributionState().const_arrays();
    amrex::Long different_cells = amrex::ParReduce(
        amrex::TypeList<amrex::ReduceOpSum>{}, amrex::TypeList<amrex::Long>{},
        plain_two_state, amrex::IntVect(0),
        [=] AMREX_GPU_DEVICE(int box, int i, int j,
                             int k) noexcept -> amrex::GpuTuple<amrex::Long> {
          for (int q = 0; q < lbm3d::d3q19::ndir; ++q) {
            auto const* plain_bytes = reinterpret_cast<unsigned char const*>(
                &plain_two_values[box](i, j, k, q));
            auto const* zero_bytes = reinterpret_cast<unsigned char const*>(
                &zero_two_values[box](i, j, k, q));
            for (std::size_t byte = 0; byte < sizeof(lbm3d::Population);
                 ++byte) {
              if (plain_bytes[byte] != zero_bytes[byte]) {
                return {amrex::Long(1)};
              }
            }
          }
          return {amrex::Long(0)};
        });
    amrex::ParallelDescriptor::ReduceLongSum(different_cells);
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
        different_cells == 0,
        "Zero sparse sponge strength must match no-sponge AA storage after "
        "both parities.");
  }
  amrex::Finalize();
}
