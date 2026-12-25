// Host AMReX contract for the production initialization and diagnostic paths.
// Use a huge logical domain but allocate only two small patches.
#include <CoarseFineInterface.H>
#include <CoveredCellPlan.H>
#include <FieldReadback.H>
#include <InitialMacroWriter.H>
#include <InitialStateWriter.H>
#include <LBM3D.H>
#include <MassReduction.H>
#include <MetricReduction.H>
#include <PeerLayout.H>
#include <PhysicalStateDiagnosticsPlan.H>
#include <RefinementBoxLimits.H>
#include <SurfaceStencil.H>
#include <VolumeStrips.H>

#include <AMReX.H>
#include <AMReX_BoxIterator.H>
#include <AMReX_Print.H>
#include <AMReX_ParallelContext.H>
#include <AMReX_ParallelDescriptor.H>
#include <mpi.h>
#include <array>
#include <climits>
#include <cmath>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string_view>
#include <vector>

namespace {
using namespace amrex;
using namespace lbm3d;

int failures = 0;
void Check(bool pass, char const* label) {
  if (!pass) {
    ++failures;
    Print() << "FAIL " << label << '\n';
  }
}

void VolumeExclusions() {
  // Exercise shared bytes, complete interior bytes and a partial final byte.
  for (int first = 2; first < 35; ++first)
    for (int last = first; last < 35; ++last) {
      std::array<std::uint8_t, 5> bits{};
      FieldReadback::ExcludeRange(bits.data(), 0, 1);
      FieldReadback::ExcludeRange(bits.data(), first, last - first + 1);
      for (int i = 0; i < 40; ++i)
        Check(FieldReadback::Excluded(bits.data(), i) ==
                  (i == 0 || (i >= first && i <= last)),
              "volume exclusion bitmap");
    }
}

void VolumeWindows() {
  namespace pd = amrex::ParallelDescriptor;
  Box const region(IntVect(-64, -32, 4), IntVect(63, 31, 67));
  BoxArray boxes(region);
  boxes.maxSize(IntVect(64, 32, 64));
  Vector<int> ranks;
  int const last = pd::NProcs() - 1;
  for (int i = 0; i < boxes.size(); ++i)
    ranks.push_back(boxes[i].smallEnd(0) < 0 ? 0 : last);
  auto plan = volume::PlanStrips(boxes, DistributionMapping(ranks), region);
  bool const active = last && (pd::MyProc() == 0 || pd::MyProc() == last);
  Check(plan.size() == (active ? 2u : 0u),
        "only strip participants retain windows");
  if (plan.size() == 2) {
    Check(plan[0].writer == 0 && plan[1].writer == last,
          "balance equally split strips");
    Check(plan[0].round == 0 && plan[1].round == 1 &&
              plan[0].box.numPts() == volume::capacity &&
              plan[1].box.numPts() == volume::capacity &&
              plan[0].box.smallEnd() == region.smallEnd() &&
              plan[1].box.bigEnd() == region.bigEnd(),
          "bounded complete rows");
  }
  for (int i = 0; i < boxes.size(); ++i)
    ranks[i] = boxes[i].smallEnd(1) < 0 ? 0 : last;
  Check(volume::PlanStrips(boxes, DistributionMapping(ranks), region).empty(),
        "keep complete rows local");
  if (pd::NProcs() != 4)
    return;
  // Pair 0/1, then 1/2, then 0/2. Rank 0 skips the middle round.
  Box const chain(IntVect(0), IntVect(127, 95, 63));
  BoxArray parts(chain);
  parts.maxSize(IntVect(64, 32, 64));
  ranks.clear();
  for (int i = 0; i < parts.size(); ++i)
    ranks.push_back((parts[i].smallEnd(1) / 32 + parts[i].smallEnd(0) / 64) %
                    3);
  plan = volume::PlanStrips(parts, DistributionMapping(ranks), chain);
  Check(plan.size() == (pd::MyProc() == 3 ? 0u : 2u),
        "sparse strip participation");
  if (pd::MyProc() == 0 && plan.size() == 2)
    Check(plan[0].round == 0 && plan[1].round == 2, "strip round gap");
}

void SubgroupMetrics() {
  namespace pd = amrex::ParallelDescriptor;
  namespace context = amrex::ParallelContext;
  // Keep the original three FABs while changing the diagnostic communicator.
  // With four ranks each parity group has one owner and one empty rank.
  int const last = pd::NProcs() - 1;
  Box domain(IntVect(0), IntVect(11, 3, 3));
  Geometry geom(domain, RealBox({0., 0., 0.}, {12., 4., 4.}), 0, {1, 1, 1});
  BoxArray boxes(domain);
  boxes.maxSize(4);
  DistributionMapping owners(Vector<int>{last, 0, 0});
  CaseDefinition def;
  def.initial_condition = [](InitialStateWriter& writer) {
    writer.Fill([](int, int, int) noexcept {
      return MacroscopicState{1., 1. / 16., 0., 0.};
    });
  };
  LBM3D solver(.02, {}, def, geom, {boxes, owners});
  solver.InitData();
  auto check_state = [&](int blocks) {
    auto const state = ReducePhysicalStateMetrics(solver);
    Check(state.valid_cells == 64 * blocks, "context valid-cell count");
    if (blocks)
      Check(state.Valid() && std::abs(state.mean_rho - 1.) < 1.e-8 &&
                std::abs(state.mean_kinetic - 1. / 512.) < 1.e-9,
            "context uniform means");
    else
      Check(!state.Valid() && state.mean_rho == 0. &&
                state.mean_kinetic == 0. && state.max_ma == 0.,
            "empty context has no state metrics");
  };
  check_state(3);
  context::push(MPI_COMM_SELF);
  check_state(2 * (pd::MyProc() == 0) + (pd::MyProc() == last));
  context::pop();

  int const group = pd::MyProc() % 2;
  MPI_Comm comm;
  BL_MPI_REQUIRE(
      MPI_Comm_split(pd::Communicator(), group, -pd::MyProc(), &comm));
  context::push(comm);
  check_state(2 * (group == 0) + (group == last % 2));
  int const n = context::NProcsSub();
  Real totals[] = {Real(group + 1), Real(context::MyProcSub())};
  Long first = pd::MyProc();
  unsigned long long count = (1ULL << 40) + group;
  lbm3d::detail::ReduceMetrics(MPI_SUM, totals);
  lbm3d::detail::ReduceMetric(MPI_MIN, first);
  lbm3d::detail::ReduceMetric(MPI_SUM, count);
  // Full-case exchange across subgroups. Only rank zero sends and only the
  // last rank receives. One rank exercises self, four include idle ranks.
  std::vector<int> send(pd::NProcs()), receive(send.size()), positions;
  if (pd::MyProc() == 0)
    send.back() = 3;
  peer_layout::ExchangeCounts(send, receive);
  int const expected = pd::MyProc() == pd::NProcs() - 1 ? 12 : 0;
  Check(peer_layout::ScaleCounts(receive, positions, 4) == expected &&
            receive.front() == expected && positions.front() == 0 &&
            (positions.size() == 1 || positions.back() == expected),
        "global peer counts and empty ranges");

  // Interleave full-case integrals with context-local diagnostics. Include
  // a contribution from the last global rank only, even when groups differ.
  Real const ranks = pd::NProcs();
  Real volume = 1;
  std::array<Real, 4> flux{Real(pd::MyProc()), 1., -1.,
                           pd::MyProc() == pd::NProcs() - 1 ? 1. : 0.};
  lbm3d::detail::SumCaseIntegral(volume);
  lbm3d::detail::SumCaseIntegral(flux);
  context::pop();
  BL_MPI_REQUIRE(MPI_Comm_free(&comm));
  Check(volume == ranks && flux[0] == ranks * (ranks - 1) / 2 &&
            flux[1] == ranks && flux[2] == -ranks && flux[3] == 1.,
        "case integrals must include all AMReX ranks");
  Check(totals[0] == Real(group + 1) * n &&
            totals[1] == Real(n) * (n - 1) / 2 && first == group &&
            count == ((1ULL << 40) + group) * n,
        "diagnostics must reduce only within the current AMReX context");
}

template <class Test> bool Rejected(Test test, std::string_view reason) {
  try {
    test();
  } catch (std::runtime_error const& err) {
    if (std::string_view(err.what()).find(reason) == std::string_view::npos)
      throw;
    return true;
  }
  return false;
}

void PeerLimits() {
  static_assert(!peer_layout::Fits(0, 1, 0));
  std::vector<int> counts{INT_MAX / 4 - 1, 0, 1}, positions;
  Check(peer_layout::ScaleCounts(counts, positions, 4) == INT_MAX / 4 * 4 &&
            positions[1] == counts[0] && positions[2] == counts[0] &&
            counts[1] == 0 && counts[2] == 4,
        "last valid peer displacement");
  for (auto values :
       {std::vector<int>{INT_MAX / 4, 1}, std::vector<int>{0, -1}})
    Check(Rejected([&] { peer_layout::ScaleCounts(values, positions, 4); },
                   "MPI count or displacement"),
          "invalid peer count");
  std::vector<int> ranks(ParallelDescriptor::NProcs());
  Check(Rejected([&] { peer_layout::ExchangeCounts(ranks, {}); },
                 "one slot per rank"),
        "missing receive slots");
}

void GhostWidths() {
  Box domain(IntVect(0), IntVect(7));
  Geometry geom(domain, RealBox({0., 0., 0.}, {8., 8., 8.}), 0, {1, 1, 1});
  BoxArray boxes(domain);
  DistributionMapping owners(boxes);
  for (int axis = -1; axis < 3; ++axis) {
    IntVect halo(0);
    if (axis >= 0)
      halo[axis] = 1;
    Print() << "ghost=" << halo << '\n';
    MultiFab macro(boxes, owners, 4, halo);
    macro.setVal(0.);
    macro.setVal(1., 0, 1, 0);
    InitialMacroWriter pre(macro, geom);
    Check(Rejected(
              [&] {
                pre.Fill([](int, int, int) noexcept {
                  return MacroscopicState{1., 0., 0., 0.};
                });
              },
              "Initial macro field requires") == (axis >= 0),
          "preprocess ghost");

    DistributionFab f(boxes, owners, 19, 1);
    InitialStateWriter writer(f, geom, {}, {});
    Check(Rejected([&] { writer.FillFromMacroField(macro); },
                   "Initial macro field layout") == (axis >= 0),
          "solver ghost");
    if (axis < 0) {
      for (MFIter mfi(f); mfi.isValid(); ++mfi)
        for (BoxIterator it(mfi.validbox()); it.ok(); ++it)
          for (int q = 0; q < 19; ++q)
            Check(f[mfi](it(), q) == 0.f, "equilibrium deviation");
    }
    CaseDefinition def;
    def.initial_condition = [](InitialStateWriter&) {};
    def.sponge_reference = SpongeReferenceState{1., {}};
    def.sponge_strength = std::make_shared<MultiFab>(boxes, owners, 1, halo);
    // The CPU Arena cannot satisfy the next (GPU-access) check. Only
    // malformed shapes may fail the earlier zero-ghost assertion.
    try {
      LBM3D solver(.02, {}, def, geom, {boxes, owners});
      Check(axis < 0, "sponge accepted ghost");
    } catch (std::runtime_error const& error) {
      std::string_view message(error.what());
      auto expected =
          axis < 0 ? "device-accessible Arena" : "A sponge field needs";
      Check(message.find(expected) != std::string_view::npos, "sponge ghost");
    }
  }
}

void Scales() {
  auto cube = [](int n) { return Box(IntVect(0), IntVect(n - 1)); };
  // 2^21 cubed is exactly one more than the largest signed 64-bit count.
  for (int ratio : {2, 4, 8, 8 << 16}) {
    int n = (1 << 21) / ratio;
    Check(grid::CanRefine(cube(n - 1), ratio), "last safe cube");
    Check(!grid::CanRefine(cube(n), ratio), "logical volume overflow");
  }
  auto slice = [](int x) { return Box(IntVect(x, 0, 0), IntVect(x, 1, 1)); };
  Check(grid::CanRefineByTwo(slice(INT_MIN / 2)), "negative endpoint");
  Check(!grid::CanRefineByTwo(slice(INT_MIN / 2 - 1)), "negative overflow");
  Check(!grid::CanRefineByTwo(slice(INT_MAX / 2)), "exclusive upper overflow");
  Check(
      !grid::CanRefineByTwo(Box(IntVect(INT_MIN / 2, 0, 0), IntVect(-1, 1, 1))),
      "length overflow");
  Check(SurfacePatchCells(cube(1284)) == 1290 * 1290 * 1290, "shell extent");
  Check(!SurfacePatchCells(cube(1285)), "shell volume overflow");
  Check(!SurfacePatchCells(slice(INT_MAX - 3)) &&
            !SurfacePatchCells(slice(INT_MIN + 2)),
        "shell coordinate overflow");
  Box projected(IntVect(-8), IntVect(-3));
  CoarseFineInterface::ValidateLayout(BoxArray(grow(projected, 2)),
                                      BoxArray(refine(projected, 2)),
                                      BoxArray(projected));
  Check(Rejected(
            [&] {
              CoarseFineInterface::ValidateLayout(BoxArray(cube(16)),
                                                  BoxArray(cube(4)),
                                                  BoxArray(cube(1 << 20)));
            },
            "Fixed 2:1 refinement exceeds"),
        "coarse volume overflow");
}

void Diagnose(int step) {
  constexpr int cells = 1 << 20;
  IntVect lo(-100, -200, -300);
  Box domain(lo, lo + IntVect(cells - 1));
  Geometry geom(domain, RealBox({0., 0., 0.}, {cells, cells, cells}), 0,
                {1, 1, 1});
  IntVect first(-20, -7, 800000);
  BoxArray boxes(Box(first - IntVect(2), first + IntVect(13, 5, 5)));
  boxes.maxSize(8);
  DistributionMapping owners(Vector<int>{ParallelDescriptor::NProcs() - 1, 0});
  CaseDefinition def;
  DistributionFab* state = nullptr;
  // Synthetic impulse only for the invalid-moment fixture. No time integration.
  def.uniform_body_force.x = std::numeric_limits<Real>::max();
  def.initial_condition = [&](InitialStateWriter& writer) {
    writer.RestoreRaw(step, [&](DistributionFab& f) {
      f.setVal(0.f);
      state = &f;
      return [] {};
    });
  };
  LBM3D solver(.02, {}, def, geom, {boxes, owners, false});
  solver.InitData();
  Check(CheckPhysicalState(solver).Valid(), "valid sparse state");
  Real const mass = solver.TotalMass();
  ParallelContext::push(MPI_COMM_SELF);
  Real const nested_mass = solver.TotalMass();
  ParallelContext::pop();
  Check(mass > 0 && nested_mass == mass, "global sparse mass in subcontext");
  auto put = [&](IntVect cell, int q, float value) {
    // Interior +x and -x links use the opposite slot at the upstream cell
    // after an odd number of completed steps.
    if (step % 2 && q) {
      cell[0] += q == 1 ? -1 : 1;
      q = 3 - q;
    }
    for (int id : state->IndexArray())
      if (boxes[id].contains(cell))
        (*state)[id](cell, q) = value;
  };
  auto second = first + IntVect(8, 0, 0);
  put(second, 1, -1.f);
  put(first, 2, -1.f);
  put(first + IntVect(0, 1, 0), 0, -1.f);
  auto expect = [&](PhysicalStateCheck const& result, Long n, IntVect cell,
                    int q) {
    Print() << "step=" << step << " invalid=" << result.invalid_cells
            << " cell=" << IntVect(result.first_cell)
            << " q=" << result.first_direction << '\n';
    Check(result.invalid_cells == n && result.first_located &&
              result.step == step && IntVect(result.first_cell) == cell &&
              result.first_direction == q,
          "physical location");
  };
  expect(CheckPhysicalState(solver), 3, first, 2);
  CoveredCellPlan mask(*state, BoxArray(Box(first, first)));
  LBM3D const* levels[] = {&solver};
  expect(lbm3d::detail::CheckPhysicalStates(levels, {&mask, 1}), 2, second, 1);
  CoveredCellPlan empty(*state, BoxArray{});
  Check(empty.Empty(), "empty coverage does not allocate a mask");
  expect(lbm3d::detail::CheckPhysicalStates(levels, {&empty, 1}), 3, first, 2);
  if (step % 2 == 0) {
    // All populations remain positive, but rho=1/8 makes the corrected
    // velocity overflow. The direction sentinel must be 19.
    state->setVal(0.f);
    for (int id : state->IndexArray())
      if (boxes[id].contains(first))
        for (int q = 0; q < 19; ++q)
          (*state)[id](first, q) =
              float(-.875 * d3q19::weight_numerators[q] / 36.);
    expect(CheckPhysicalState(solver), 1, first, 19);
  }
}
} // namespace

int main(int argc, char** argv) {
  amrex::Initialize(argc, argv);
  amrex::SetErrorHandler(
      [](char const* error) { throw std::runtime_error(error); });
  SubgroupMetrics();
  VolumeExclusions();
  VolumeWindows();
  PeerLimits();
  GhostWidths();
  Scales();
  Diagnose(2);
  Diagnose(3);
  amrex::ParallelDescriptor::ReduceIntMax(failures);
  amrex::Print() << "LAYOUT_LIMITS failures=" << failures << '\n';
  amrex::SetErrorHandler(nullptr);
  amrex::Finalize();
  return failures ? 1 : 0;
}
