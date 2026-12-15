"""Check parser extension ownership and configuration replay without AMReX."""

from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest


ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / "Source" / "Input"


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
                ["./check", ROOT / "Examples/FixedSTL/preprocess.inputs"],
                cwd=directory,
                check=True,
                timeout=10,
            )


CHECK = r"""
#include "UserInput.H"
#include <cassert>
#include <fstream>
#include <iostream>
#include <iterator>
#include <stdexcept>
#include <string>

using namespace lbm3d::input;

void ReadExtension(OptionReader& options) {
  auto const& interval =
      options.Read("observer.interval", "probe.interval", 1, {"2"});
  options.Set("probe.stride", {std::to_string(interval.Integer(1) * 2)});
}

int main(int argc, char** argv) {
  std::string const base = "package.directory = package\n"
                           "fluid.kinematic_viscosity = 0.02\n"
                           "run.max_steps = 5\n";
  auto const config = Parse("run.inputs", base, Stage::Solve, ReadExtension);
  assert(config.parameters.at("probe.interval") == Values{"2"});
  assert(config.parameters.at("probe.stride") == Values{"4"});
  auto const replay =
      Parse("saved.inputs", config.summary, Stage::Solve, ReadExtension);
  assert(replay.parameters == config.parameters);

  // The external case name must survive replay even when the internal
  // initializer is shared with uniform flows.
  assert(argc == 2);
  std::ifstream file(argv[1]);
  assert(file.good());
  std::string const text{std::istreambuf_iterator<char>(file), {}};
  auto const fixed = Parse(argv[1], text, Stage::Preprocess);
  assert(fixed.parameters.at("case.kind") == Values{"uniform"});
  assert(fixed.summary.find("case.type = fixed_stl") != std::string::npos);
  assert(Parse("saved.inputs", fixed.summary, Stage::Preprocess).parameters ==
         fixed.parameters);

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
