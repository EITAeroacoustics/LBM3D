"""Exercise staged CSV and XDMF writes on a local filesystem without MPI."""

from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest


INCLUDE = Path(__file__).resolve().parents[2] / "Source" / "Application"


@unittest.skipUnless(shutil.which("c++"), "requires a C++17 compiler")
class StagedTextFileTest(unittest.TestCase):
    def test_staged_output(self):
        with tempfile.TemporaryDirectory() as directory:
            subprocess.run(
                [
                    "c++",
                    "-std=c++17",
                    "-I",
                    str(INCLUDE),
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
            subprocess.run(["./check"], cwd=directory, check=True, timeout=10)


CHECK = r"""
#include "StagedTextFile.H"
#include <cassert>
#include <csignal>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <sys/resource.h>
using lbm3d::StagedTextFile;
namespace fs = std::filesystem;

std::string Read(char const* path) {
  std::ifstream input(path);
  return {std::istreambuf_iterator<char>(input), {}};
}

void CheckOffsets() {
  StagedTextFile file;
  assert(file.Create("probe.partial"));
  assert(!StagedTextFile{}.Create("probe.partial"));
  file.Stream() << "step" << ',' << "rho\n";
  assert(file.FlushAndCheck() == 9);
  assert(Read("probe.partial") == "step,rho\n");
  std::string const rows(1024 * 256, '1');
  file.Stream() << rows << '\n';
  assert(file.FlushAndCheck() == 10 + static_cast<off_t>(rows.size()));
  assert(file.Finish("probe"));
  assert(!fs::exists("probe.partial"));
  assert(Read("probe") == "step,rho\n" + rows + "\n");
}

void CheckTruncation() {
  StagedTextFile file;
  assert(file.Create("data.partial"));
  file.Stream() << "header\n" << std::flush;
  file.Stream() << "row\n";
  fs::resize_file("data.partial", 0);
  assert(file.FlushAndCheck() < 0);
  assert(!file.Finish("data"));
  assert(!fs::exists("data"));
}

void CheckIdentity() {
  for (std::string mode : {"replace", "symlink", "hardlink", "append"}) {
    StagedTextFile file;
    auto const path = mode + ".partial";
    assert(file.Create(path));
    file.Stream() << "mine" << std::flush;
    if (mode == "replace" || mode == "symlink") {
      fs::rename(path, mode + ".saved");
      if (mode == "replace")
        std::ofstream(path) << "fake";
      else
        fs::create_symlink(mode + ".saved", path);
    } else if (mode == "hardlink") {
      fs::create_hard_link(path, mode + ".extra");
    } else {
      std::ofstream(path, std::ios::app) << '!';
    }
    assert(file.FlushAndCheck() < 0);
    assert(!file.Finish(mode));
    assert(!fs::exists(mode));
  }
}

void CheckPublication() {
  StagedTextFile file;
  assert(file.Create("plane.partial"));
  file.Stream() << "ours";
  std::ofstream("plane") << "other";
  assert(!file.Finish("plane"));
  assert(Read("plane") == "other" && Read("plane.partial") == "ours");
}

void CheckSeries() {
  StagedTextFile first, next;
  assert(first.Create("grid.tmp"));
  first.Stream() << "<grid>1</grid>";
  assert(first.Finish());
  assert(!StagedTextFile{}.Resume("grid.tmp", "<grid>", "bad"));
  assert(next.Resume("grid.tmp", "<grid>", "</grid>"));
  next.Stream() << "<grid>2</grid>";
  assert(next.Finish("grid"));
  assert(Read("grid") == "<grid>1</grid><grid>2</grid>");
}

void CheckWriteError() {
  std::signal(SIGXFSZ, SIG_IGN);
  struct rlimit limit{1, 1};
  assert(::setrlimit(RLIMIT_FSIZE, &limit) == 0);
  StagedTextFile file;
  assert(file.Create("full.partial"));
  file.Stream() << "too long";
  assert(!file.Finish("full"));
  assert(!fs::exists("full") && fs::exists("full.partial"));
}

int main() {
  CheckOffsets();
  CheckTruncation();
  CheckIdentity();
  CheckPublication();
  CheckSeries();
  CheckWriteError();
}
"""
