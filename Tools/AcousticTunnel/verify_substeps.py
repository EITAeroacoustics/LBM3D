"""Re-link a diagnostic-only executable from a matching Ninja build. No in-tree writes."""

from pathlib import Path
import shlex
import shutil
import subprocess
import sys
import tempfile

from plan import require


def build(folder, target):
    root = Path(__file__).resolve().parents[2]
    source = Path("Source/Solver/FixedHierarchyDriver.cpp")
    commands = subprocess.check_output(
        ["ninja", "-t", "commands", "exaflow"], cwd=folder, text=True
    ).splitlines()
    (compile_line,) = [shlex.split(s) for s in commands if str(source) + " -o " in s]
    original = Path(compile_line[compile_line.index("-c") + 1])
    require(original.read_bytes() == (root / source).read_bytes(), "driver mismatch")
    data = original.read_text()
    marker = "void FixedHierarchyDriver::AdvanceLevel("
    require(data.count(marker) == 1, "driver signature")
    extra = """
static void ObserveCompletedLevel(int level, LBM3D const& solver) {
  auto const stats = ReducePhysicalStateMetrics(solver);
  AMREX_ALWAYS_ASSERT(stats.Valid());
  amrex::Print() << std::setprecision(17) << "TUNNEL_STEP level=" << level
                 << " step=" << solver.Step() << " max_ma=" << stats.max_ma
                 << " min_f=" << stats.min_f << " min_rho=" << stats.min_rho << '\\n';
}
"""
    data = (
        "#include <PhysicalStateDiagnostics.H>\n#include <AMReX_Print.H>\n#include <iomanip>\n"
        + data.replace(marker, extra + marker)
    )
    for stage in ("Half", "Full"):
        site = "interface.FillFine" + stage + "Step();"
        require(data.count(site) == 1, "fine synchronization site")
        data = data.replace(
            site, site + "\n  ObserveCompletedLevel(level+1, *m_levels[level+1]);"
        )
    # Work on a private copy and repeat the CUDA device link for its new object.
    link = shlex.split(commands[-1])
    require(
        link[:2] == [":", "&&"] and link[-2:] == ["&&", ":"] and not target.exists(),
        "expected Ninja host link and a new destination",
    )
    link = link[2:-2]
    with tempfile.TemporaryDirectory(dir=target.parent) as name:
        cpp = Path(name) / "driver.cpp"
        obj = Path(name) / "FixedHierarchyDriver.cpp.o"
        cpp.write_text(data)
        compile_line = compile_line[: compile_line.index("-MD")]
        subprocess.run(
            [*compile_line, "-x", "cu", "-rdc=true", "-c", cpp, "-o", obj],
            cwd=folder,
            check=True,
        )
        link[link.index("-o") + 1] = str(target)
        lib = "liblbm3d_hierarchy.a"
        archive = Path(name) / lib
        shutil.copyfile(folder / lib, archive)
        subprocess.run(["ar", "rs", archive, obj], check=True)
        device = shlex.split(commands[-2])
        require(
            "-dlink" in device and lib in device and lib in link, "CUDA link required"
        )
        old = device[device.index("-o") + 1]
        for command in (device, link):
            command[command.index(lib)] = str(archive)
            command[command.index(old)] = str(Path(name) / "device.o")
        subprocess.run(device, cwd=folder, check=True)
        subprocess.run(link, cwd=folder, check=True)


if __name__ == "__main__":
    build(Path(sys.argv[1]).resolve(), Path(sys.argv[2]).resolve())
