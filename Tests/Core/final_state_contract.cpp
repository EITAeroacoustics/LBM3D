#include "TestMesh.H"

#include <CaseData.H>
#include <CompositeMetrics.H>
#include <DiagnosticOptions.H>
#include <GridLayout.H>
#include <UserInput.H>
#include <InitialStateWriter.H>
#include <LBM3D.H>
#include <ModelOptions.H>
#include <RunDiagnostics.H>
#include <StateMetrics.H>

#include <AMReX.H>
#include <AMReX_GpuLaunch.H>
#include <AMReX_MFIter.H>
#include <AMReX_ParallelDescriptor.H>
#include <AMReX_ParmParse.H>
#include <AMReX_Print.H>

#include <limits>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>

namespace {
// Check only host metadata. Do not construct a model or advance a flow.
void CheckModelInputs() {
  using lbm3d::ModelOptions;
  auto identity = [](ModelOptions const& model, bool sponge = false) {
    std::ostringstream out;
    out.precision(17);
    model.AppendIdentity(out, sponge);
    return out.str();
  };
  AMREX_ALWAYS_ASSERT(
      identity(ModelOptions::Parse("laminar", {}, "resolved", {})) ==
      " turbulence=laminar wall=resolved");
  AMREX_ALWAYS_ASSERT(
      identity(ModelOptions::Parse("smagorinsky", 0., "resolved", {})) ==
      " smagorinsky=v1 cs=0 closure=v1 filter_width_ratio=1 wall=resolved");
  auto const volume_les =
      ModelOptions::Parse("smagorinsky", 0.125, "resolved", {});
  AMREX_ALWAYS_ASSERT(identity(volume_les, true) ==
                      identity(volume_les) +
                          " type_ii_tau=positive_molecular_v1");
  auto const zero = ModelOptions::Parse("smagorinsky", 0., "resolved", {});
  AMREX_ALWAYS_ASSERT(identity(zero, true) == identity(zero));
  auto const flat = ModelOptions::Parse("smagorinsky", 0.125, "spalding", {});
  AMREX_ALWAYS_ASSERT(
      identity(flat) ==
      " smagorinsky=v1 cs=0.125 closure=v1 filter_width_ratio=1 "
      "wall=spalding=v1 kappa=0.40000000000000002 "
      "B=5.5 sample=old_center layer=1 reflection=same_cell_v1");

  AMREX_ALWAYS_ASSERT(identity(flat) ==
                      identity(ModelOptions::Parse(
                          "smagorinsky", 0.125, "spalding", 1, 1, 0.4, 5.5)));
  AMREX_ALWAYS_ASSERT(identity(flat) !=
                      identity(ModelOptions::Parse(
                          "smagorinsky", 0.125, "spalding", {}, 1, 0.41, 5.5)));
  AMREX_ALWAYS_ASSERT(
      identity(flat) !=
      identity(ModelOptions::Parse("smagorinsky", 0.0625, "spalding", 1, 2)));
  auto parse = [](std::string const& options) {
    return lbm3d::input::Parse(
        "model.inputs",
        "package.directory = package\nfluid.kinematic_viscosity = 0.06\n"
        "run.max_steps = 30\n" +
            options,
        lbm3d::input::Stage::Solve, lbm3d::ReadModelOptions);
  };
  auto const defaults = parse("").parameters;
  AMREX_ALWAYS_ASSERT(defaults.at("turbulence.model").front() == "laminar" &&
                      defaults.at("wall.model").front() == "resolved" &&
                      !defaults.count("turbulence.cs") &&
                      !defaults.count("wall.sample_layer"));
  auto reject = [&](std::string const& options, std::string const& source) {
    try {
      parse(options);
    } catch (std::runtime_error const& error) {
      AMREX_ALWAYS_ASSERT(std::string(error.what()).find(source) !=
                          std::string::npos);
      return;
    }
    amrex::Abort("Accepted invalid model configuration: " + options);
  };
  reject("turbulence.cs = 0", "model.inputs:4  turbulence.cs");
  reject("wall.model = spalding", "model.inputs:4  wall.model");
  reject("wall.sample_layer = 2", "model.inputs:4  wall.sample_layer");
  std::string const les = "turbulence.model = smagorinsky\n";
  auto const curved = les + "turbulence.cs = 0.16\nwall.model = eb_wmles\n";
  auto const eb =
      parse(curved + "wall.law = pge\nwall.pge.kappa = 0.43\n").parameters;
  AMREX_ALWAYS_ASSERT(eb.at("wall.law").front() == "pge" &&
                      eb.at("wall.pge.kappa").front() == "0.43" &&
                      !eb.count("wall.kappa"));
  parse(curved);
  for (auto const* bad :
       {"wall.law = unknown", "wall.sample_layer = 1",
        "wall.reflection = same_cell", "wall.kappa = 0.4",
        "wall.pge.intercept = 5", "wall.sample_height_over_h = 0",
        "wall.sample_height_over_h = 2.1", "wall.spalding.kappa = -1",
        "wall.spalding.intercept = 100000"})
    reject(curved + bad, "model.inputs:7");
  reject(curved + "wall.law = pge\nwall.pge.kappa = 0", "model.inputs:8");
  reject("wall.law = pge", "model.inputs:4");
  reject("wall.model = eb_wmles", "model.inputs:4");
  reject(les + "turbulence.cs = 0\nwall.model = eb_wmles", "model.inputs:5");
  auto const j = ModelOptions::Parse("smagorinsky", .16, "eb_wmles", {});
  auto model = j;
  model.eb.pge = true;
  AMREX_ALWAYS_ASSERT(identity(j) != identity(model));
  auto const before = identity(model);
  model.eb.logarithmic.intercept += .1;
  AMREX_ALWAYS_ASSERT(identity(model) != before);
  reject(les, "missing required key turbulence.cs");
  reject(les + "turbulence.cs = 1e300", "model.inputs:5  turbulence.cs");
  reject(les + "turbulence.cs = 0.125\nwall.model = eb_spalding",
         "excluded from the LES baseline");
  reject(les + "turbulence.cs = 0\nwall.model = spalding",
         "model.inputs:5  turbulence.cs");
  reject(les + "turbulence.cs = 0.125\nwall.model = spalding\n"
               "wall.sample_layer = 0",
         "model.inputs:7  wall.sample_layer");
  reject(les + "turbulence.cs = 0\nrun.benchmark = t16",
         "t16 requires turbulence.model=laminar");
}
} // namespace

int main(int argc, char* argv[]) {
  amrex::Initialize(argc, argv);
  {
    std::string mode;
    amrex::ParmParse("test").get("mode", mode);
    auto mesh = ReadTestMesh();
    lbm3d::CaseDefinition definition;
    definition.initial_condition = [](lbm3d::InitialStateWriter& writer) {
      writer.Fill([] AMREX_GPU_DEVICE(int, int, int) noexcept {
        return lbm3d::MacroscopicState{1.0, 0.0, 0.0, 0.0};
      });
    };
    lbm3d::GridLayout layout = mesh.layout;
    if (mode == "partial_metrics") {
      amrex::Box partial = mesh.geometry.Domain();
      partial.setBig(0, partial.smallEnd(0) + partial.length(0) / 2 - 1);
      amrex::BoxArray boxes(partial);
      layout = {boxes, amrex::DistributionMapping(boxes), false};
    }
    lbm3d::LBM3D solver(0.06, {}, std::move(definition), mesh.geometry,
                        std::move(layout));
    lbm3d::DiagnosticsConfig const config(mesh.geometry);
    lbm3d::PreparedDiagnostics inputs;
    lbm3d::StepObserver::Levels levels{&solver};
    bool const probe_fault = mode == "probe_fault";
    if (probe_fault)
      inputs.Prepare(config,
                     {{mesh.geometry, mesh.layout.boxes, mesh.layout.mapping}});
    lbm3d::RunDiagnostics diagnostics(config, inputs, levels, probe_fault);
    if (mode == "valid") {
      CheckModelInputs();
      // Two plans in one process must preserve their own observer settings
      // and resolve identical output names against their own probe groups.
      auto first = config;
      first.metrics_interval = 3;
      first.probe_groups = {{"first.csv", "samples.csv", {"rho"}, 1, "first"}};
      auto second = first;
      second.metrics_interval = 7;
      second.probe_groups.front().name = "second";
      lbm3d::PreparedDiagnostics first_inputs;
      lbm3d::RunDiagnostics first_observer(first, first_inputs, levels);
      {
        lbm3d::PreparedDiagnostics second_inputs;
        lbm3d::RunDiagnostics second_observer(second, second_inputs, levels);
        AMREX_ALWAYS_ASSERT(first_observer.MetricsInterval() == 3 &&
                            second_observer.MetricsInterval() == 7);
        auto files = [](std::string const& name) {
          auto const prefix = "probe." + name + ".";
          auto const parsed = lbm3d::input::Parse(
              "probe.inputs",
              "package.directory = package\nfluid.kinematic_viscosity = "
              "0.06\nrun.max_steps = 1\nprobe.groups = " +
                  name + "\n" + prefix + "points_file = points.csv\n" + prefix +
                  "output_file = samples.csv\n" + prefix +
                  "fields = density\n" + prefix + "interval_steps = 1\n",
              lbm3d::input::Stage::Solve, lbm3d::ReadDiagnosticOptions);
          return parsed.files.Resolve();
        };
        auto const a = files(first.probe_groups.front().name);
        auto const b = files(second.probe_groups.front().name);
        AMREX_ALWAYS_ASSERT(
            a.size() == 2 && b.size() == 2 &&
            a[0].key == "probe.first.output_file" && a[1].key == a[0].key &&
            b[0].key == "probe.second.output_file" && b[1].key == b[0].key &&
            a[0].resolved == b[0].resolved &&
            a[1].path == "samples.csv.partial");
      }
      AMREX_ALWAYS_ASSERT(first_observer.MetricsInterval() == 3 &&
                          diagnostics.MetricsInterval() ==
                              config.metrics_interval);
    }
    solver.InitData();
    if (probe_fault) {
      namespace pd = amrex::ParallelDescriptor;
      AMREX_ALWAYS_ASSERT(pd::NProcs() == 2 && config.probe_groups.size() == 2);
      diagnostics.InitializeObservers();
      solver.AdvanceOneStep();
      diagnostics.AfterStep(solver);
      diagnostics.PrepareCheckpoint();
      solver.AdvanceOneStep();
      // Damage only the non-writer after a valid authorized prefix. A
      // negative rest population leaves velocity finite but density invalid.
      if (pd::MyProc() == 1) {
        auto& distribution =
            const_cast<lbm3d::DistributionFab&>(solver.DistributionState());
        auto const invalid =
            config.probe_groups.front().linear
                ? std::numeric_limits<lbm3d::Population>::quiet_NaN()
                : lbm3d::EncodePopulation(-2., 1. / 3.);
        for (amrex::MFIter mfi(distribution, false); mfi.isValid(); ++mfi) {
          auto const state = distribution[mfi].array();
          amrex::ParallelFor(mfi.validbox(), [=] AMREX_GPU_DEVICE(
                                                 int i, int j, int k) noexcept {
            state(i, j, k, 0) = invalid;
          });
        }
      }
      diagnostics.AfterStep(solver);
      int rejected = 0;
      try {
        diagnostics.PrepareCheckpoint();
      } catch (std::runtime_error const& e) {
        amrex::Print() << e.what() << '\n';
        rejected = 1;
      }
      pd::ReduceIntSum(rejected);
      AMREX_ALWAYS_ASSERT(rejected == pd::NProcs());
    } else if (mode == "valid_composite" || mode == "invalid_composite") {
      lbm3d::CaseDefinition second_definition;
      second_definition.initial_condition =
          [](lbm3d::InitialStateWriter& writer) {
            writer.Fill([] AMREX_GPU_DEVICE(int, int, int) noexcept {
              return lbm3d::MacroscopicState{1.0, 0.0, 0.0, 0.0};
            });
          };
      lbm3d::LBM3D second(0.06, {}, std::move(second_definition), mesh.geometry,
                          mesh.layout);
      second.InitData();
      solver.AdvanceOneStep();
      second.AdvanceOneStep();
      if (mode == "invalid_composite" &&
          amrex::ParallelDescriptor::MyProc() == 1) {
        auto& distribution =
            const_cast<lbm3d::DistributionFab&>(second.DistributionState());
        bool injected = false;
        for (amrex::MFIter mfi(distribution, false); mfi.isValid(); ++mfi) {
          amrex::Box const box = mfi.validbox();
          amrex::IntVect const cell = box.smallEnd();
          auto const state = distribution[mfi].array();
          lbm3d::Population const invalid =
              lbm3d::EncodePopulation(-0.01, 1.0 / 3.0);
          amrex::ParallelFor(
              amrex::Box(cell, cell),
              [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept {
                state(i, j, k, 0) = invalid;
              });
          injected = true;
          break;
        }
        AMREX_ALWAYS_ASSERT_WITH_MESSAGE(injected,
                                         "Rank 1 needs a local test box.");
      }
      lbm3d::CompositeStateSampler sampler({&solver, &second},
                                           {amrex::BoxArray{}});
      lbm3d::CheckedCompositeMoments(sampler);
    } else if (mode == "partial_metrics") {
      lbm3d::PrintStateMetrics(solver);
    } else {
      solver.AdvanceOneStep();
      if (mode == "nonfinite" || mode == "negative") {
        // Inject a bad completed state through the test fixture only.
        auto& distribution =
            const_cast<lbm3d::DistributionFab&>(solver.DistributionState());
        for (amrex::MFIter mfi(distribution, false); mfi.isValid(); ++mfi) {
          amrex::IntVect const cell(0);
          if (!mfi.validbox().contains(cell)) {
            continue;
          }
          auto const state = distribution[mfi].array();
          lbm3d::Population const invalid =
              mode == "nonfinite"
                  ? std::numeric_limits<lbm3d::Population>::quiet_NaN()
                  : lbm3d::EncodePopulation(-0.01, 1.0 / 3.0);
          amrex::ParallelFor(
              amrex::Box(cell, cell),
              [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept {
                state(i, j, k, 0) = invalid;
              });
        }
      } else {
        AMREX_ALWAYS_ASSERT_WITH_MESSAGE(mode == "valid", "Unknown test mode.");
      }
      diagnostics.Finish(solver);
    }
  }
  amrex::Finalize();
}
