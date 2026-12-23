#include "RefinementFieldStream.H"
#include <SingleLevelDriver.H>
#include <FixedHierarchyDriver.H>
#include <InitialStateWriter.H>
#include <TaylorGreenVortex.H>

#include <AMReX.H>
#include <AMReX_BoxIterator.H>
#include <AMReX_ParmParse.H>

#include <cmath>
#include <iomanip>
#include <map>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
using namespace amrex;
using namespace lbm3d;
using Levels = std::vector<LBM3D const*>;
enum class Flow { Vortex, Shear, Pulse, Uniform };

struct Experiment {
  Flow flow;
  int base;
  int levels;
  int shift = 0;
  int direction = 0;
  Real speed = 0;
};

constexpr int reference_cells = 128;
constexpr int front = 40;
constexpr int first_probe = 32;
constexpr int probe_count = 16;
constexpr Real shear_rate = 0.0005;
constexpr Real amplitude = 0.0001;
constexpr Real sound_speed = 0.57735026918962576451;

CaseDefinition Initial(Experiment experiment, GridLayout layout) {
  CaseDefinition definition;
  definition.initial_condition = [=](InitialStateWriter& writer) {
    auto const& geometry = writer.Geom();
    Real const dx = geometry.CellSize(0);
    if (experiment.flow == Flow::Vortex) {
      // Use the same host initial condition as the T28 preprocessor.
      std::array<Real, 3> const upper{64, 64, 64}, lower{}, spacing{dx, dx, dx};
      MultiFab macros(layout.boxes, layout.mapping, 4, 0,
                      MFInfo().SetArena(The_Cpu_Arena()));
      for (MFIter mfi(macros); mfi.isValid(); ++mfi) {
        auto const values = macros.array(mfi);
        for (BoxIterator it(mfi.validbox()); it.ok(); ++it) {
          auto const& p = it();
          auto const state = tgv3d::InitializeCell(p[0], p[1], p[2], lower,
                                                   upper, spacing, 0.02);
          values(p, 0) = state.rho;
          values(p, 1) = state.ux;
          values(p, 2) = state.uy;
          values(p, 3) = state.uz;
        }
      }
      writer.FillFromMacroField(macros);
      return;
    }
    writer.Fill([=] AMREX_GPU_DEVICE(int i, int, int) noexcept {
      Real const x = (i + 0.5) * dx;
      if (experiment.flow == Flow::Pulse) {
        Real const offset = (x - front + experiment.direction * 9.0) / 2.5;
        Real const pulse = amplitude * std::exp(-0.5 * offset * offset);
        return Moments{1 + pulse, experiment.direction * sound_speed * pulse, 0,
                       0};
      }
      Real const uy =
          experiment.flow == Flow::Shear ? shear_rate * (x - front) : 0;
      return Moments{1, experiment.speed, uy, 0};
    });
  };
  return definition;
}

void CheckSpongeGuard() {
  // Only the last rank owns a FAB. The refined patch covers [2,5]^3, so a
  // dense L0 field may damp x=0 but must leave x=1 untouched.
  int const owner = ParallelDescriptor::NProcs() - 1;
  DistributionMapping const mapping(Vector<int>{owner});
  GridLayout const base{BoxArray(Box(IntVect(0), IntVect(7))), mapping};
  GridLayout const fine{BoxArray(Box(IntVect(4), IntVect(11))), mapping};
  auto domain = [](int n) {
    return Geometry(Box(IntVect(0), IntVect(n - 1)),
                    RealBox({0., 0., 0.}, {8., 8., 8.}), 0,
                    Array<int, 3>{1, 1, 1});
  };
  SolverParameters parameters(.06);
  parameters.max_step = 1;
  auto check = [&](int components, int active_x, std::string const& expected) {
    auto strength =
        std::make_shared<MultiFab>(base.boxes, mapping, components, 0);
    for (MFIter mfi(*strength); mfi.isValid(); ++mfi) {
      auto const field = strength->array(mfi);
      ParallelFor(mfi.validbox(),
                  [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept {
                    field(i, j, k) = i == active_x ? .1 : 0.;
                  });
    }
    auto initial = Initial({Flow::Uniform, 8, 2}, base);
    initial.sponge_strength = strength;
    initial.sponge_reference = SpongeReferenceState{1., {}};
    std::string error;
    amrex::SetErrorHandler(
        [](char const* message) { throw std::runtime_error(message); });
    try {
      FixedHierarchyDriver driver(
          parameters, {}, {initial, Initial({Flow::Uniform, 8, 2}, fine)},
          {domain(8), domain(16)}, {base, fine});
    } catch (std::runtime_error const& e) {
      error = e.what();
    }
    amrex::SetErrorHandler(nullptr);
    AMREX_ALWAYS_ASSERT(expected.empty()
                            ? error.empty()
                            : error.find(expected) != std::string::npos);
  };
  check(1, 0, "");
  check(1, 1,
        ParallelDescriptor::MyProc() == owner ? "Active level-0 sponge" : "");
  check(2, 1, "A sponge field needs");
}

template <class Sample> void Run(Experiment experiment, Sample const& sample) {
  bool const vortex = experiment.flow == Flow::Vortex;
  Real const length = vortex ? 64 : 96;
  SolverParameters parameters(0.06);
  parameters.max_step = int((vortex ? 40 : 34) * experiment.base / length);
  std::vector<CaseDefinition> definitions;
  std::vector<Geometry> geometries;
  std::vector<GridLayout> layouts;
  for (int level = 0; level < experiment.levels; ++level) {
    int const width = experiment.base << level;
    Box domain(IntVect(0), IntVect(width - 1));
    geometries.emplace_back(domain,
                            RealBox({0., 0., 0.}, {length, length, length}), 0,
                            Array<int, 3>{1, 1, 1});
    Box patch = domain;
    if (level > 0 && vortex) {
      int const start = (width - experiment.base) / 2;
      patch = Box(IntVect(start), IntVect(start + experiment.base - 1));
      patch.shift(0, experiment.shift * width / 64);
    } else if (level > 0) {
      patch = amrex::refine(Box(IntVect(front, 4, 4), IntVect(79, 91, 91)), 2);
    }
    BoxArray boxes(patch);
    boxes.maxSize(vortex ? std::min(64, experiment.base / 2) : 48);
    layouts.push_back({boxes, DistributionMapping(boxes)});
    definitions.push_back(Initial(experiment, layouts.back()));
  }
  if (experiment.levels == 1) {
    SingleLevelDriver driver(parameters, {}, std::move(definitions.front()),
                             geometries.front(), layouts.front());
    auto observe = [&](LBM3D const& solver) { sample(Levels{&solver}); };
    driver.Run(observe, nullptr, observe);
  } else {
    FixedHierarchyDriver driver(parameters, {}, std::move(definitions),
                                std::move(geometries), std::move(layouts));
    auto observe = [&](FixedHierarchyDriver const& hierarchy) {
      Levels solvers;
      for (int level = 0; level < hierarchy.LevelCount(); ++level)
        solvers.push_back(&hierarchy.Level(level));
      sample(solvers);
    };
    driver.Run(observe, nullptr, observe);
  }
}

// Only the single-rank, small reference comparison needs density snapshots.
// No field is gathered across ranks or written to disk.
FArrayBox Density(LBM3D const& solver) {
  auto macros = lbm3d::test::MakeMacros(solver);
  FArrayBox density(macros.boxArray().minimalBox(), 1, The_Cpu_Arena());
  for (MFIter mfi(macros, false); mfi.isValid(); ++mfi) {
    auto const box = mfi.validbox();
    FArrayBox local(box, 1, The_Pinned_Arena());
    Gpu::dtoh_memcpy(local.dataPtr(), macros[mfi].dataPtr(),
                     box.numPts() * sizeof(Real));
    for (BoxIterator it(box); it.ok(); ++it) {
      density(it()) = local(it());
    }
  }
  return density;
}

void VortexStudy() {
  AMREX_ALWAYS_ASSERT(ParallelDescriptor::NProcs() == 1);
  std::map<int, FArrayBox> reference;
  auto time = [](Levels const& levels) {
    return levels[0]->Step() * levels[0]->TimeStep();
  };
  Run({Flow::Vortex, reference_cells, 1}, [&](Levels const& levels) {
    Real const t = time(levels);
    if (t == 0 || t == 4 || t == 8 || t == 40)
      reference.emplace(int(t), Density(*levels[0]));
  });
  AMREX_ALWAYS_ASSERT(reference.size() == 4);
  std::vector<Experiment> cases;
  for (int depth = 1; depth <= 4; ++depth)
    cases.push_back({Flow::Vortex, 16, depth});
  for (int shift : {-8, 8})
    for (int depth : {2, 4})
      cases.push_back({Flow::Vortex, 16, depth, shift});
  for (int base : {32, 64})
    for (int depth : {1, 2})
      cases.push_back({Flow::Vortex, base, depth});
  std::map<int, FArrayBox> uniform;
  for (auto const& run : cases)
    Run(run, [&](Levels const& solvers) {
      Real const t = time(solvers);
      if (t != int(t) || !reference.count(int(t)))
        return;
      auto const& fine = reference.at(int(t));
      std::vector<FArrayBox> fields;
      for (auto solver : solvers)
        fields.push_back(Density(*solver));
      if (run.levels == 1)
        uniform.insert_or_assign(int(t), Density(*solvers.front()));
      Real shell_max = 0, remote_max = 0;
      if (run.levels > 1) {
        auto const covered = amrex::coarsen(fields[1].box(), 2);
        auto const shell = amrex::grow(covered, 1);
        for (BoxIterator it(fields[0].box()); it.ok(); ++it) {
          auto const cell = it();
          if (covered.contains(cell))
            continue;
          auto const difference =
              std::abs(fields[0](cell) - uniform.at(int(t))(cell));
          Real& peak = shell.contains(cell) ? shell_max : remote_max;
          peak = std::max(peak, difference);
        }
      }
      Real sum = 0, mass = 0;
      std::array<Real, 3> face{};
      std::array<Real, 3> band{};
      std::array<Long, 3> count{};
      // Same physical masks for all runs, including the uniform controls.
      for (BoxIterator it(fine.box()); it.ok(); ++it) {
        auto const& p = it();
        Real rho = 0;
        for (int lev = run.levels - 1; lev >= 0; --lev) {
          auto cell = amrex::coarsen(p, reference_cells / (run.base << lev));
          if (fields[lev].box().contains(cell)) {
            rho = fields[lev](cell);
            break;
          }
        }
        AMREX_ALWAYS_ASSERT(rho > 0 && std::isfinite(rho));
        Real const error = rho - fine(p);
        sum += error * error;
        mass += rho - 1;
        for (int index = 0; index < 3; ++index) {
          int const center = 64 + 16 * (index - 1);
          int const radius = std::max({std::abs(2 * p[0] + 1 - 2 * center),
                                       std::abs(2 * p[1] + 1 - 128),
                                       std::abs(2 * p[2] + 1 - 128)});
          // Compare disjoint x-face windows at the three possible positions.
          if (std::abs(std::abs(2 * p[0] + 1 - 2 * center) - 64) < 8 &&
              p[1] >= 48 && p[1] < 80 && p[2] >= 48 && p[2] < 80)
            face[index] += error * error;
          if (std::abs(radius - 64) < 8) {
            band[index] += error * error;
            ++count[index];
          }
        }
      }
      Real const cells = fine.box().numPts();
      std::cout << std::setprecision(17) << "CF_TGV " << run.base << " "
                << run.levels << " " << run.shift << " " << int(t) << " "
                << std::sqrt(sum / cells) << " " << mass / cells;
      for (int index = 0; index < 3; ++index) {
        AMREX_ALWAYS_ASSERT(count[index] == 197632);
        std::cout << " " << std::sqrt(band[index] / count[index]);
      }
      for (auto error : face)
        std::cout << " " << std::sqrt(error / (16 * 32 * 32));
      std::cout << " " << shell_max << " " << remote_max << '\n';
    });
}

// Probe the active side only. Two fine x samples straddle each coarse center.
// All stencils remain outside the transverse edge's domain of dependence.
void SampleLine(Experiment experiment, Levels const& levels) {
  Real const time = levels[0]->Step() * levels[0]->TimeStep();
  if (time != int(time))
    return;
  constexpr int components = 5;
  constexpr int size = probe_count * 2 * components;
  std::array<Real, size> samples{};
  Gpu::DeviceVector<Real> device(size);
  Gpu::copy(Gpu::hostToDevice, samples.begin(), samples.end(), device.begin());
  Real* data = device.data();
  GpuArray<int, d3q19::ndir> xy{};
  for (int q = 0; q < d3q19::ndir; ++q)
    xy[q] = d3q19::cx[q] * d3q19::cy[q];
  for (auto solver : levels) {
    int const ratio = solver->DomainGeometry().Domain().length(0) / 96;
    int const lo = first_probe * ratio;
    int const hi = (first_probe + probe_count) * ratio;
    int const mid = 48 * ratio;
    Box const line(IntVect(lo, mid, mid), IntVect(hi - 1, mid, mid));
    Real const correction = 1 - 0.5 / solver->RelaxationTime();
    auto const reader = solver->MakePhysicalPopulationReader();
    auto const& state = solver->DistributionState();
    bool const split = experiment.levels > 1;
    for (MFIter mfi(state, false); mfi.isValid(); ++mfi) {
      Box const part = line & mfi.validbox();
      if (!part.ok())
        continue;
      auto const stored = state.const_array(mfi);
      int const local = state.localindex(mfi.index());
      ParallelFor(part, [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept {
        if (split && ratio == 1 && i >= front)
          return;
        Real values[d3q19::ndir];
        reader.ReadCell(stored, i, j, k, values);
        auto const moments = reader.MomentsFrom(values, local, i, j, k);
        Real pxy = 0;
        for (int q = 0; q < d3q19::ndir; ++q)
          pxy += values[q] * xy[q];
        Real* row = data + components * ((i - lo) * 2 / ratio);
        row[0] = moments.rho;
        row[1] = moments.ux;
        row[2] = moments.uy;
        row[3] = -correction * (pxy - moments.rho * moments.ux * moments.uy);
        row[4] = 1;
      });
    }
  }
  Gpu::streamSynchronizeAll();
  Gpu::copy(Gpu::deviceToHost, device.begin(), device.end(), samples.begin());
  ParallelDescriptor::ReduceRealSum(samples.data(), size);
  if (!ParallelDescriptor::IOProcessor())
    return;
  for (int probe = 0; probe < probe_count; ++probe) {
    auto const* row = samples.data() + components * 2 * probe;
    bool const fine = experiment.base == 192 ||
                      (experiment.levels == 2 && probe + first_probe >= front);
    AMREX_ALWAYS_ASSERT(row[4] == 1 && row[components + 4] == int(fine));
    std::cout << std::setprecision(17) << "CF_LINE " << int(experiment.flow)
              << " " << experiment.direction << " " << experiment.speed << " "
              << experiment.base << " " << experiment.levels << " " << int(time)
              << " " << first_probe + probe;
    for (int component = 0; component < 4; ++component) {
      Real const value =
          (row[component] + row[component + components]) / (1 + int(fine));
      AMREX_ALWAYS_ASSERT(std::isfinite(value));
      std::cout << " " << value;
    }
    std::cout << '\n';
  }
}

void LineStudy() {
  for (auto experiment : {Experiment{Flow::Shear, 96, 1},
                          Experiment{Flow::Shear, 96, 1, 0, 0, 0.04},
                          Experiment{Flow::Uniform, 96, 1, 0, 0, 0.04},
                          Experiment{Flow::Pulse, 96, 1, 0, 1},
                          Experiment{Flow::Pulse, 96, 1, 0, -1}}) {
    for (int mode = 0; mode < 3; ++mode) {
      experiment.base = mode == 2 ? 192 : 96;
      experiment.levels = mode == 1 ? 2 : 1;
      Run(experiment,
          [&](Levels const& solvers) { SampleLine(experiment, solvers); });
    }
  }
}
} // namespace

int main(int argc, char** argv) {
  amrex::Initialize(argc, argv);
  {
    std::string study;
    amrex::ParmParse("test").get("study", study);
    if (study == "vortex")
      VortexStudy();
    else if (study == "line")
      LineStudy();
    else if (study == "sponge_guard")
      CheckSpongeGuard();
    else
      amrex::Abort("Unknown diagnostic test.study");
  }
  amrex::Finalize();
}
