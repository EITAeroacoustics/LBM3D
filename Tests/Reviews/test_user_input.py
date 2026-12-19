"""Check parser extension ownership and configuration replay without AMReX."""

from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest


ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / "Source" / "Input"
PREPROCESS = ROOT / "Source" / "Preprocess"


@unittest.skipUnless(shutil.which("c++"), "requires a C++20 compiler")
class UserInputTest(unittest.TestCase):
    def test_module_options(self):
        with tempfile.TemporaryDirectory() as directory:
            subprocess.run(
                [
                    "c++",
                    "-std=c++20",
                    "-I",
                    str(SOURCE),
                    str(SOURCE / "UserInput.cpp"),
                    "-x",
                    "c++",
                    "-",
                    "-o",
                    "check",
                ],
                cwd=directory,
                input=CHECK,
                text=True,
                check=True,
            )
            subprocess.run(
                ["./check"],
                cwd=directory,
                check=True,
                timeout=10,
            )

    def test_registered_cases(self):
        self.check_cases(benchmarks=True)

    def test_minimal_cases(self):
        self.check_cases(benchmarks=False)

    def check_cases(self, *, benchmarks):
        includes = [SOURCE, PREPROCESS]
        if benchmarks:
            includes.extend(
                ROOT / "Benchmarks" / name
                for name in ("TGV3D", "SquareDuct", "Sphere3D", "ChannelWMLES")
            )
        with tempfile.TemporaryDirectory() as directory:
            subprocess.run(
                [
                    "c++",
                    "-std=c++20",
                    f"-DLBM_HAS_BENCHMARK_CASES={int(benchmarks)}",
                    *(f"-I{path}" for path in includes),
                    SOURCE / "UserInput.cpp",
                    SOURCE / "FilePlan.cpp",
                    PREPROCESS / "CaseRegistry.cpp",
                    PREPROCESS / "PreprocessInput.cpp",
                    "-x",
                    "c++",
                    "-",
                    "-o",
                    "check",
                ],
                cwd=directory,
                input=CASES,
                text=True,
                check=True,
            )
            subprocess.run(
                ["./check", ROOT / "Examples"], cwd=directory, check=True, timeout=10
            )


CHECK = r"""
#include "UserInput.H"
#include <cassert>
#include <iostream>
#include <stdexcept>
#include <string>

using namespace lbm3d::input;

void ReadExtension(OptionReader& options) {
  auto const& interval =
      options.Read("observer.interval", "probe.interval", 1, {"2"});
  options.Set("probe.stride", {std::to_string(interval.Integer(1) * 2)});
}

int main() {
  std::string const base = "package.directory = package\n"
                           "fluid.kinematic_viscosity = 0.02\n"
                           "run.max_steps = 5\n";
  auto const config = Parse("run.inputs", base, Stage::Solve, ReadExtension);
  assert(config.parameters.at("probe.interval") == Values{"2"});
  assert(config.parameters.at("probe.stride") == Values{"4"});
  auto const replay =
      Parse("saved.inputs", config.summary, Stage::Solve, ReadExtension);
  assert(replay.parameters == config.parameters);

  int failures = 0;
  auto reject = [&](ReadOptions read, std::string key, std::string reason,
                    std::string extra = {}) {
    try {
      Parse("run.inputs", base + extra, Stage::Solve, read);
      std::cerr << "Unexpectedly accepted " << key << " (" << reason << ")\n";
    } catch (std::runtime_error const& error) {
      std::string const message = error.what();
      if (message.find(key) != std::string::npos &&
          message.find(reason) != std::string::npos)
        return;
      std::cerr << "Unexpected diagnostic for " << key << ": " << message
                << '\n';
    }
    ++failures;
  };

  reject(nullptr, "run.max_steps", "duplicate key", "run.max_steps = 6\n");
  reject(
      [](OptionReader& options) {
        options.Read("observer.interval", "", 1, {""});
      },
      "observer.interval", "invalid default");
  reject(
      [](OptionReader& options) {
        options.Read("observer.name", "", 1, {"first#second"});
      },
      "observer.name", "invalid default");
  reject(
      [](OptionReader& options) {
        options.Read("run.max_steps", "observer.limit");
      },
      "run.max_steps", "already read");
  reject(
      [](OptionReader& options) {
        options.Read("observer.interval", "probe.interval", 1, {"2"});
        options.Read("observer.interval", "second.interval", 1, {"3"});
      },
      "observer.interval", "already read");

  // Check collisions in either registration order and for equal values.
  reject([](OptionReader& options) { options.Set("package.path", {"wrong"}); },
         "package.path", "already assigned");
  reject([](OptionReader& options) { options.Set("max_step", {"10"}); },
         "max_step", "already assigned");
  reject(
      [](OptionReader& options) {
        options.Read("a.interval", "probe.interval");
        options.Read("b.interval", "probe.interval");
      },
      "probe.interval", "already assigned", "a.interval = 2\nb.interval = 2\n");
  reject(
      [](OptionReader& options) {
        options.Set("probe.interval", {"2"});
        options.Set("probe.interval", {"2"});
      },
      "probe.interval", "already assigned");
  reject([](OptionReader& options) { options.Set("", {"1"}); }, "", "empty");
  reject([](OptionReader& options) { options.Set("probe.interval", {}); }, "",
         "empty");
  return failures != 0;
}
"""


CASES = r"""
#include "CaseRegistry.H"
#include <cassert>
#include <fstream>
#include <iterator>
#include <stdexcept>
#include <string>

using namespace lbm3d::input;
using namespace lbm3d::preprocess;

// Only the AMReX-dependent factories are replaced. The production registry,
// input readers and replay writer are linked unchanged in both build modes.
namespace lbm3d {
struct PreprocessCase { std::string kind; };
PreprocessCase MakeUniformCase() { return {"uniform"}; }
}
#if LBM_HAS_BENCHMARK_CASES
namespace tgv3d {
lbm3d::PreprocessCase MakePreprocessCase() { return {"tgv"}; }
}
namespace channel {
lbm3d::PreprocessCase MakePreprocessCase() { return {"channel_wmles"}; }
}
namespace square_duct {
lbm3d::PreprocessCase MakePreprocessCase() { return {"square_duct"}; }
}
namespace sphere3d {
lbm3d::PreprocessCase MakePreprocessCase() { return {"sphere_static"}; }
}
#endif

int main(int argc, char** argv) {
  assert(argc == 2);
  auto load = [&](std::string name, std::string file_name = "preprocess.inputs") {
    std::ifstream file(std::string(argv[1]) + "/" + name + "/" + file_name);
    assert(file.good());
    return std::string(std::istreambuf_iterator<char>(file), {});
  };
  auto parse = [](std::string const& text) {
    return Parse("preprocess.inputs", text, Stage::Preprocess, ReadPreprocessOptions);
  };
  auto check = [&](std::string name, std::string type, std::string kind) {
    auto const config = parse(load(name));
    assert(config.parameters.at("case.kind") == Values{kind});
    assert(config.summary.find("case.type = " + type + "\n") != std::string::npos);
    assert(parse(config.summary).parameters == config.parameters);
    assert(FindNativeCase(kind).make().kind == kind);
    return config.parameters;
  };
  auto reject = [&](std::string text, std::string diagnostic) {
    try {
      parse(text);
      assert(false);
    } catch (std::runtime_error const& error) {
      assert(std::string(error.what()).find(diagnostic) != std::string::npos);
    }
  };
  auto const flow = check("UniformFlow", "uniform", "uniform");
  assert(flow.at("case.x_min.type") == Values{"velocity_inlet"});
  auto const assembly = check("Assembly", "assembly", "uniform");
  assert((assembly.at("surface.body_names") == Values{"lower", "upper"}));
  reject(load("Assembly") + "\nsurface.stl_file = body.stl\n", "assembly");
  reject(load("Assembly") + "\nbody.third.region = rotor\n", "stationary");
  auto const fixed = check("FixedSTL", "fixed_stl", "uniform");
  assert(fixed.count("surface.stl_file"));
  assert(!fixed.count("case.x_min.type"));
  assert(fixed.at("case.boundary_x") == Values{"periodic"});
  reject(load("FixedSTL") + "\nforce.density_x = 1\n", "force.density_x");
  reject(load("UniformFlow") + "\ninitial.velocity_amplitude = 0.2\n",
         "initial.velocity_amplitude");
  reject("package.directory=p\ncase.type=unknown\n", "case.type");
  try {
    FindNativeCase("fixed_stl");
    assert(false);
  } catch (std::invalid_argument const&) {}
#if LBM_HAS_BENCHMARK_CASES
  auto const channel_case = parse(load("ChannelWMLES", "perturbed.inputs"));
  assert(channel_case.parameters.at("case.kind") == Values{"channel_wmles"});
  assert(FindNativeCase("channel_wmles").make().kind == "channel_wmles");
  assert(parse(channel_case.summary).parameters == channel_case.parameters);
  auto const vortex = check("TGV3D", "tgv", "tgv");
  assert(vortex.at("tgv.U0") == Values{"0.02"});
  check("RefinedTGV", "tgv", "tgv");
  auto const duct = check("SquareDuct", "square_duct", "square_duct");
  assert(duct.at("geometry.is_periodic") == Values({"0","1","0"}));
  assert(duct.at("duct.force_y") == Values{"0.00006"});
  reject(load("SquareDuct") + "\nrefinement.mode = regions\n",
         "fixed refinement does not support body force");
  auto const sphere = check("RefinedSphere3D", "sphere_static", "sphere_static");
  assert(sphere.at("sphere.center_z") == Values{"16"});
  assert(sphere.at("sphere.inlet_outlet") == Values{"1"});
  assert(sphere.at("sphere.boundary_y") == Values{"symmetry"});
  assert(sphere.at("sphere.outlet_density") == Values{"1"});
#else
  for (auto name : {"TGV3D", "SquareDuct", "RefinedSphere3D"})
    reject(load(name), "LBM_BUILD_BENCHMARK_CASES=ON");
#endif
}
"""
