#include <AMReX.H>

#include <MultiRegionDriver.H>
#include <StepObserver.H>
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
    std::vector<CaseRegion> expected;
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
      if (name == "stationary") {
        regions.back().id = 0;
        regions.back().velocity = VelocityFrame::InertialAbsolute;
      } else {
        auto& entry = regions.back();
        entry.id = name == "rear" ? 7 : name == "front" ? 2 : 9;
        entry.velocity = VelocityFrame::InertialAbsolute;
        entry.motion.axis = {0, 0, 1};
        CaseRegion c;
        c.body = name;
        c.id = entry.id;
        c.motion_level = c.field_level = 0;
        c.motion_dt = 1;
        c.motion = entry.motion;
        expected.push_back(c);
      }
    }
    auto invalid = regions;
    invalid.back().name = invalid.front().name;
    try {
      MultiRegionDriver duplicate(invalid);
      amrex::Abort("Duplicate name accepted");
    } catch (std::invalid_argument const&) {
    }
    invalid = regions;
    invalid.front().id = -1;
    try {
      MultiRegionDriver unbound(invalid);
      amrex::Abort("Unbound region accepted");
    } catch (std::invalid_argument const&) {
    }
    auto unlabelled = regions;
    for (auto& region : unlabelled)
      region.velocity = VelocityFrame::Unknown;
    MultiRegionDriver unknown(unlabelled);
    try {
      unknown.RequireRegion(expected.front(), 0, 1.);
      amrex::Abort("Undeclared velocity accepted");
    } catch (std::runtime_error const&) {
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
      struct Observe final : StepObserver {
        std::vector<CaseRegion> const* cases;
        int last = -1, flushed = -1;
        void Initialize(Levels const& l) override {
          last = l.front()->Step();
          for (auto const& c : *cases)
            AMREX_ALWAYS_ASSERT(Regions()->RequireRegion(c, last, 1.).name ==
                                c.body);
        }
        void AfterStep(Levels const& l) override {
          ++last;
          AMREX_ALWAYS_ASSERT(last == l.front()->Step());
          for (auto const& c : *cases)
            AMREX_ALWAYS_ASSERT(Regions()->RequireRegion(c, last, 1.).name ==
                                c.body);
        }
        void BeforeCheckpoint(Levels const& l) override {
          AMREX_ALWAYS_ASSERT(last == l.front()->Step());
          flushed = last;
        }
      } observer;
      observer.cases = &expected;
      observer.BindRegions(driver);
      StepObserver::Levels base{levels.front().get()};
      observer.Initialize(base);
      auto reject = [&](CaseRegion bad) {
        try {
          driver.RequireRegion(bad, driver.Step(), 1.);
        } catch (std::exception const&) {
          return;
        }
        amrex::Abort("invalid region binding accepted");
      };
      auto bad = expected.front();
      bad.body = "other";
      reject(bad);
      bad = expected.front();
      bad.id = 999;
      reject(bad);
      bad = expected.front();
      bad.motion.initial_angle_deg += 1.;
      reject(bad);
      for (int i = 0; i < 5; ++i)
        driver.Advance(check, [&](auto const& states) {
          check(states);
          observer.AfterStep(base);
        });
      observer.BeforeCheckpoint(base);
      AMREX_ALWAYS_ASSERT(observer.flushed == 5 * (batch + 1));
    }
    AMREX_ALWAYS_ASSERT(callbacks == 20);
  }
  amrex::Finalize();
}
