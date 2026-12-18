#include <AMReX.H>

#include <MultiRegionDriver.H>
#include <AMReX_ParmParse.H>
#include <memory>
#include <stdexcept>
#include <GridLayout.H>
#include <InitialStateWriter.H>

#include <cmath>
#include <utility>

int main(int argc, char* argv[]) {
  amrex::Initialize(argc, argv);
  {
    lbm3d::CaseDefinition case_definition;
    case_definition.initial_condition = [](lbm3d::InitialStateWriter& writer) {
      writer.Fill([] AMREX_GPU_DEVICE(int, int, int) noexcept {
        return lbm3d::Moments{1.0, 0.0, 0.0, 0.0};
      });
    };
    amrex::Box domain(amrex::IntVect(0), amrex::IntVect(3));
    amrex::RealBox bounds(0.0, 0.0, 0.0, 4.0, 4.0, 4.0);
    amrex::Array<int, 3> periodic{1, 1, 1};
    amrex::Geometry geometry(domain, bounds, 0, periodic);
    // One box leaves extra MPI ranks without local cells.
    amrex::BoxArray boxes(domain);
    lbm3d::GridLayout layout{boxes, amrex::DistributionMapping(boxes)};
    using namespace lbm3d;
    std::vector<std::unique_ptr<LBM3D>> levels;
    std::vector<RegionStep> regions;
    amrex::Vector<std::string> names;
    amrex::ParmParse().getarr("regions", names);
    for (auto const& name : names) {
      levels.push_back(std::make_unique<LBM3D>(
          0.06, lbm3d::PhysicsParameters{}, case_definition, geometry, layout));
      levels.back()->InitData();
      RigidRotation motion;
      if (name != "stationary") {
        amrex::ParmParse input(name);
        input.get("rotation_rate", motion.rotation_rate);
        input.get("initial_angle_deg", motion.initial_angle_deg);
        std::string direction;
        input.get("direction", direction);
        AMREX_ALWAYS_ASSERT(direction == "cw" || direction == "ccw");
        if (direction == "cw")
          motion.direction = RigidRotation::Direction::Clockwise;
        motion.center = {1, 2, 3};
        motion.axis = {0, 0, 2};
      }
      regions.push_back({name, levels.back().get(), motion});
    }
    auto invalid = regions;
    invalid.back().name = invalid.front().name;
    try {
      MultiRegionDriver duplicate(invalid);
      amrex::Abort("Duplicate name accepted");
    } catch (std::invalid_argument const&) {
    }
    int callbacks = 0;
    auto check = [&](auto const& states) {
      AMREX_ALWAYS_ASSERT(states.size() == 4);
      int const step = (callbacks + 1) / 2;
      for (auto const& state : states) {
        AMREX_ALWAYS_ASSERT(state.level->Step() == step);
        AMREX_ALWAYS_ASSERT(std::abs(state.level->TotalMass() - 64.) < 1.e-9);
      }
      ++callbacks;
      if (step != 10)
        return;
      double const rad = std::acos(-1.) / 180.;
      std::array<double, 4> expected{51., 30., 6., 0.};
      for (int i = 0; i < 4; ++i)
        AMREX_ALWAYS_ASSERT(std::abs(states[i].angle - expected[i] * rad) <
                            1.e-12);
      auto point = states.front().motion.Transform({2, 2, 3}, 10.);
      AMREX_ALWAYS_ASSERT(std::abs(point[1] - 2 - std::sin(51 * rad)) < 1.e-12);
      auto velocity = states[2].motion.Velocity({2, 2, 3});
      AMREX_ALWAYS_ASSERT(std::abs(velocity[1] + 5.4 * rad) < 1.e-12);
    };
    for (int batch = 0; batch < 2; ++batch) {
      MultiRegionDriver driver(regions);
      for (int i = 0; i < 5; ++i)
        driver.Advance(check, check);
    }
    AMREX_ALWAYS_ASSERT(callbacks == 20);
  }
  amrex::Finalize();
}
