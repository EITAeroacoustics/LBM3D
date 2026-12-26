// One owning rank, all others idle. A fault on an idle rank must stop the
// owner before another step, including restored and wall-clock polling steps.
#include <CollectiveCallback.H>
#include <FixedHierarchyDriver.H>
#include <InitialStateWriter.H>
#include <MultiRegionDriver.H>
#include <RunControl.H>
#include <SingleLevelDriver.H>

#include <AMReX.H>
#include <AMReX_ParallelDescriptor.H>
#include <AMReX_Print.H>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

// Each check arms the counter in a callback, after state initialization.
static int step_votes = -1;
extern "C" int MPI_Allreduce(void const* send, void* recv, int count,
                             MPI_Datatype type, MPI_Op op, MPI_Comm comm) {
  if (step_votes >= 0 && send == MPI_IN_PLACE && count == 1 &&
      type == MPI_INT && op == MPI_MAX)
    ++step_votes;
  return PMPI_Allreduce(send, recv, count, type, op, comm);
}

namespace {
using namespace lbm3d;
namespace pd = amrex::ParallelDescriptor;

struct Fault : std::runtime_error {
  Fault() : std::runtime_error("callback failure") {}
};

void FailLast() {
  if (pd::MyProc() == pd::NProcs() - 1)
    throw Fault{};
}

template <typename Action>
void Expect(std::string phase, int step, Action action) {
  try {
    action();
  } catch (Fault const&) {
    AMREX_ALWAYS_ASSERT(pd::NProcs() == 1);
    return;
  } catch (std::runtime_error const& e) {
    auto const expected = phase + " step=" + std::to_string(step) +
                          " rank=" + std::to_string(pd::NProcs() - 1) +
                          ": callback failure";
    AMREX_ALWAYS_ASSERT(pd::NProcs() > 1 && expected == e.what());
    return;
  }
  amrex::Abort("Callback failure did not propagate");
}

GridLayout Layout(int lo, int hi) {
  return {amrex::BoxArray(amrex::Box(amrex::IntVect(lo), amrex::IntVect(hi))),
          amrex::DistributionMapping(amrex::Vector<int>{0})};
}

amrex::Geometry Domain(int n) {
  return {amrex::Box(amrex::IntVect(0), amrex::IntVect(n - 1)),
          amrex::RealBox({0., 0., 0.}, {8., 8., 8.}),
          0,
          {1, 1, 1}};
}

void Rest(InitialStateWriter& writer, int step = 0) {
  writer.RestoreRaw(step, [step](DistributionFab& state) {
    for (int q = 0; q < d3q19::ndir; ++q) {
      auto const w =
          amrex::Real(d3q19::weight_numerators[q]) / d3q19::weight_denominator;
      state.setVal(EncodePopulation(w, w), q, 1, 0);
    }
    return [step] {
      if (step == 1)
        FailLast();
    };
  });
}

void CheckSubcommunicators() {
  // A one-rank communicator must preserve the original exception type.
  try {
    detail::CollectiveCallback(MPI_COMM_SELF, "self", 1, [] { throw Fault{}; });
    amrex::Abort("Lost local callback failure");
  } catch (Fault const&) {
  }
  if (pd::NProcs() != 4)
    return;
  // Reverse each pair so the selected sender differs from its global rank.
  int const group = pd::MyProc() % 2;
  MPI_Comm comm;
  BL_MPI_REQUIRE(
      MPI_Comm_split(pd::Communicator(), group, -pd::MyProc(), &comm));
  bool caught = false;
  try {
    detail::CollectiveCallback(comm, "split", 3, [=] {
      if (group == 0 || pd::MyProc() == 1)
        throw std::runtime_error(std::to_string(pd::MyProc()));
    });
  } catch (std::runtime_error const& e) {
    std::string const expected =
        group == 0 ? "split step=3 rank=0: 2" : "split step=3 rank=1: 1";
    AMREX_ALWAYS_ASSERT(expected == e.what());
    caught = true;
  }
  AMREX_ALWAYS_ASSERT(caught);
  BL_MPI_REQUIRE(MPI_Comm_free(&comm));
}

void CheckSingle() {
  SolverParameters p(.01);
  p.wall_time_limit_s = 1000;
  p.max_step = 5;
  auto run = [&](InitialCondition initialize, std::string phase, int step) {
    CaseDefinition c;
    c.initial_condition = std::move(initialize);
    SingleLevelDriver driver(p, {}, c, Domain(8), Layout(0, 7));
    auto check = [&](LBM3D const& state) {
      if (state.Step() == step)
        FailLast();
    };
    Expect(phase, step, [&] { driver.Run(check, nullptr, check); });
  };
  run(
      [](InitialStateWriter& w) {
        FailLast();
        Rest(w);
      },
      "LBM3D initial_condition", 0);
  run([](InitialStateWriter& w) { Rest(w, 1); }, "LBM3D after_halo", 1);
  auto rest = [](InitialStateWriter& w) { Rest(w); };
  run(rest, "after_init", 0);
  for (int step : {1, 2, 4, 5})
    run(rest, "after_step", step);
}

void CheckSparseSteps(bool poll_wall, int metrics_interval, int series_interval,
                      std::vector<int> const& expected, int separate_votes,
                      std::optional<int> every_step_from = std::nullopt,
                      int start = 0) {
  CaseDefinition c;
  c.initial_condition = [start](InitialStateWriter& w) { Rest(w, start); };
  SolverParameters p(.01);
  int const fail_step = expected.back();
  p.max_step = fail_step + 1;
  p.wall_time_limit_s = poll_wall ? 1000 : 0;
  SingleLevelDriver driver(p, {}, c, Domain(8), Layout(0, 7));
  detail::RunWindow const window(p, start, 1, driver.Solver().TimeStep());
  detail::ObserverSchedule const schedule(metrics_interval, series_interval,
                                          every_step_from);
  detail::RunControl::Bind(driver, window, schedule);
  std::vector<int> steps;
  Expect("after_step", fail_step, [&] {
    driver.Run([&](LBM3D const& state) {
      if (steps.empty())
        step_votes = 0;
      steps.push_back(state.Step());
      if (state.Step() == fail_step)
        FailLast();
    });
  });
  int const votes = std::exchange(step_votes, -1);
  AMREX_ALWAYS_ASSERT(steps == expected);
  AMREX_ALWAYS_ASSERT(votes == (pd::NProcs() == 1 ? 0 : separate_votes));
  AMREX_ALWAYS_ASSERT(driver.Solver().Step() == fail_step);
}

void CheckNoObserver() {
  CaseDefinition c;
  c.initial_condition = [](InitialStateWriter& w) { Rest(w); };
  SolverParameters p(.01);
  p.max_step = 2;
  SingleLevelDriver driver(p, {}, c, Domain(8), Layout(0, 7));
  detail::RunWindow const window(p, 0, 1, driver.Solver().TimeStep());
  detail::RunControl::Bind(driver, window, detail::ObserverSchedule{1});
  // Even a continuous schedule can have no after_step callback. The only
  // distributed vote must be for after_init itself.
  driver.Run({}, nullptr, [](LBM3D const&) { step_votes = 0; });
  int const votes = std::exchange(step_votes, -1);
  AMREX_ALWAYS_ASSERT(votes == (pd::NProcs() == 1 ? 0 : 1));
  AMREX_ALWAYS_ASSERT(driver.Solver().Step() == 2);
}

void CheckHierarchy() {
  CaseDefinition c;
  c.initial_condition = [](InitialStateWriter& w) { Rest(w); };
  SolverParameters p(.01);
  p.max_step = 2;
  FixedHierarchyDriver driver(p, {}, {c, c}, {Domain(8), Domain(16)},
                              {Layout(0, 7), Layout(4, 11)});
  Expect("after_step", 1, [&] { driver.Run([](auto const&) { FailLast(); }); });
  AMREX_ALWAYS_ASSERT(driver.Level(0).Step() == 1 &&
                      driver.Level(1).Step() == 2);
}

void CheckSparseHierarchy() {
  CaseDefinition c;
  c.initial_condition = [](InitialStateWriter& w) { Rest(w); };
  SolverParameters p(.01);
  p.max_step = 5;
  p.wall_time_limit_s = 1000;
  FixedHierarchyDriver driver(p, {}, {c, c}, {Domain(8), Domain(16)},
                              {Layout(0, 7), Layout(4, 11)});
  detail::RunWindow const window(p, 0, 2, driver.Level(0).TimeStep());
  detail::RunControl::Bind(driver, window, detail::ObserverSchedule{4});
  // The wall poll must carry the idle rank's failure after both fine steps.
  std::vector<int> steps;
  Expect("after_step", 4, [&] {
    driver.Run([&](auto const& hierarchy) {
      steps.push_back(hierarchy.Level(0).Step());
      if (steps.back() == 4)
        FailLast();
    });
  });
  AMREX_ALWAYS_ASSERT((steps == std::vector<int>{1, 4}));
  AMREX_ALWAYS_ASSERT(driver.Level(0).Step() == 4 &&
                      driver.Level(1).Step() == 8);
}

void CheckRegions(bool old) {
  CaseDefinition c;
  c.initial_condition = [](InitialStateWriter& w) { Rest(w); };
  LBM3D background(.01, {}, c, Domain(8), Layout(0, 7));
  LBM3D rotor(.01, {}, c, Domain(8), Layout(0, 7));
  background.InitData();
  rotor.InitData();
  MultiRegionDriver driver({{"stationary", &background, {}, nullptr, 0},
                            {"rotor", &rotor, {}, nullptr, 1}});
  int const step = old ? 0 : 1;
  Expect(old ? "MultiRegionDriver read_old" : "MultiRegionDriver publish", step,
         [&] {
           driver.Advance(
               [&](auto const&) {
                 if (old)
                   FailLast();
               },
               [&](auto const&) {
                 if (!old)
                   FailLast();
               });
         });
  AMREX_ALWAYS_ASSERT(background.Step() == step && rotor.Step() == step);
  try {
    driver.SynchronizedStates();
    amrex::Abort("Published incomplete region state");
  } catch (std::logic_error const&) {
  }
  try {
    driver.Advance();
    amrex::Abort("Resumed incomplete region step");
  } catch (std::logic_error const&) {
  }
}
} // namespace

int main(int argc, char** argv) {
  amrex::Initialize(argc, argv);
  CheckSubcommunicators();
  CheckSingle();
  CheckNoObserver();
  for (bool wall_limit : {false, true}) {
    // The first wall poll carries step 1's vote. Step 4 polls without a vote.
    CheckSparseSteps(wall_limit, 3, 0, {1, 3, 6}, wall_limit ? 2 : 3);
    CheckSparseSteps(wall_limit, 0, 3, {1, 3, 6}, wall_limit ? 2 : 3);
    // Restoring step 5 does not make step 6 an initial sample. Period 4
    // already includes period 8, and both polls can carry the vote.
    CheckSparseSteps(wall_limit, 4, 8, {8, 12}, wall_limit ? 0 : 2,
                     std::nullopt, 5);
    // Step 6 is due once. Polls at 1, 4 and 8 carry votes, including the
    // last rank's failure on the frame-only step 8.
    CheckSparseSteps(wall_limit, 3, 2, {1, 2, 3, 4, 6, 8}, wall_limit ? 3 : 6);
    // The first checkpoint starts polling at step 4. The idle rank's
    // failure on step 5 must propagate before the next frame at step 6.
    CheckSparseSteps(wall_limit, 0, 6, {1, 4, 5}, wall_limit ? 1 : 3, 4);
    // Keep polling after step 5, including the metrics step 13. At step 16
    // the wall poll must carry the last rank's failure when enabled.
    CheckSparseSteps(wall_limit, 13, 0,
                     {1, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16},
                     wall_limit ? 9 : 13, 5);
  }
  CheckHierarchy();
  CheckSparseHierarchy();
  CheckRegions(true);
  CheckRegions(false);
  amrex::Print() << "MPI callback contract passed ranks=" << pd::NProcs()
                 << '\n';
  amrex::Finalize();
  return 0;
}
