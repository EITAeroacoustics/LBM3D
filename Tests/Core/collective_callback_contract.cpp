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
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

// Count callback votes only from the first sparse sample through its run.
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

void CheckSparseSteps(bool wall_limit) {
  CaseDefinition c;
  c.initial_condition = [](InitialStateWriter& w) { Rest(w); };
  SolverParameters p(.01);
  p.max_step = 7;
  p.wall_time_limit_s = wall_limit ? 1000 : 0;
  SingleLevelDriver driver(p, {}, c, Domain(8), Layout(0, 7));
  detail::RunWindow const window(p, 0, 1, driver.Solver().TimeStep());
  detail::RunControl::Bind(driver, window, 3);
  std::vector<int> steps;
  Expect("after_step", 6, [&] {
    driver.Run([&](LBM3D const& state) {
      if (steps.empty())
        step_votes = 0;
      steps.push_back(state.Step());
      if (state.Step() == 6)
        FailLast();
    });
  });
  int const votes = std::exchange(step_votes, -1);
  AMREX_ALWAYS_ASSERT((steps == std::vector<int>{1, 3, 6}));
  // The first wall poll carries step 1's vote. Step 4 polls without a vote.
  int const separate_votes = wall_limit ? 2 : 3;
  AMREX_ALWAYS_ASSERT(votes == (pd::NProcs() == 1 ? 0 : separate_votes));
  AMREX_ALWAYS_ASSERT(driver.Solver().Step() == 6);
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
  CheckSparseSteps(false);
  CheckSparseSteps(true);
  CheckHierarchy();
  CheckRegions(true);
  CheckRegions(false);
  amrex::Print() << "MPI callback contract passed ranks=" << pd::NProcs()
                 << '\n';
  amrex::Finalize();
  return 0;
}
