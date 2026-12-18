#include <AMReX.H>

#include <CompositeMetrics.H>
#include <FixedHierarchyDriver.H>
#include <InitialStateWriter.H>
#include <LBM3D.H>

#include <cmath>
#include <utility>
#include <vector>

namespace {

lbm3d::CaseDefinition RestCase() {
  lbm3d::CaseDefinition definition;
  definition.initial_condition = [](lbm3d::InitialStateWriter& writer) {
    writer.Fill([] AMREX_GPU_DEVICE(int, int, int) noexcept {
      return lbm3d::Moments{1.0, 0.0, 0.0, 0.0};
    });
  };
  return definition;
}

} // namespace

int main(int argc, char* argv[]) {
  amrex::Initialize(argc, argv);
  {
    lbm3d::SolverParameters parameters{0.06};
    parameters.max_step = 2;
    amrex::RealBox bounds(0.0, 0.0, 0.0, 32.0, 32.0, 32.0);
    amrex::Array<int, 3> periodic{1, 1, 1};
    amrex::Box const coarse_domain(amrex::IntVect(0), amrex::IntVect(15));
    amrex::Box const fine_domain(amrex::IntVect(0), amrex::IntVect(31));
    std::vector<amrex::Geometry> geometries{
        amrex::Geometry(coarse_domain, bounds, 0, periodic),
        amrex::Geometry(fine_domain, bounds, 0, periodic)};
    amrex::Real expected_mass = coarse_domain.numPts();
    for (int axis = 0; axis < 3; ++axis) {
      expected_mass *= geometries.front().CellSize(axis);
    }
    amrex::BoxArray coarse_boxes(coarse_domain);
    coarse_boxes.maxSize(amrex::IntVect(8));
    amrex::BoxArray fine_boxes(
        amrex::Box(amrex::IntVect(8), amrex::IntVect(23)));
    fine_boxes.maxSize(amrex::IntVect(8));
    std::vector<lbm3d::GridLayout> layouts;
    layouts.push_back({coarse_boxes, amrex::DistributionMapping(coarse_boxes)});
    layouts.push_back({fine_boxes, amrex::DistributionMapping(fine_boxes)});
    lbm3d::FixedHierarchyDriver driver(parameters, {}, {RestCase(), RestCase()},
                                       std::move(geometries),
                                       std::move(layouts));
    auto check = [expected_mass](lbm3d::FixedHierarchyDriver const& current) {
      auto const& coarse = current.Level(0);
      auto const& fine = current.Level(1);
      AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
          fine.Step() == 2 * coarse.Step(),
          "Installed hierarchy must advance two fine steps per coarse step.");
      auto const moments = lbm3d::ComputeCompositeMoments(
          {&coarse, &fine}, current.CoveredRegions());
      AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
          std::abs(moments.mass - expected_mass) < 1.e-9,
          "Installed hierarchy must preserve composite rest-state mass.");
    };
    driver.Run(check, nullptr, check);
    lbm3d::CompositeStateSampler sampler(driver);
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
        sampler.CheckState().Valid() &&
            std::abs(sampler.Moments().mass - expected_mass) < 1.e-9,
        "Installed hierarchy diagnostics must preserve a valid rest state.");
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
        driver.Level(0).Step() == 2 && driver.Level(1).Step() == 4,
        "Installed hierarchy must complete both coarse AA parities.");
  }
  amrex::Finalize();
}
