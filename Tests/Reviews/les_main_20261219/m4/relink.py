"""Use the production Ninja link line for two local measurement executables."""

from pathlib import Path
import shlex
import subprocess
import sys

symbol = "_ZNK5lbm3d6detail10RunControl10FinishStepERKNS_5LBM3DE"


def link(folder, kind):
    cmd = subprocess.check_output(
        ["ninja", "-t", "commands", "exaflow"], cwd=folder, text=True
    ).splitlines()[-1]
    args = shlex.split(cmd)
    assert args[:2] == [":", "&&"] and args[-2:] == ["&&", ":"]
    args = args[2:-2]
    idx = args.index("-o")
    assert args[idx + 1] == "exaflow"
    args[idx + 1] = kind
    extra = ["-Wl,--wrap=" + symbol]
    if kind == "trace":
        extra += ["-Wl,--wrap=cudaLaunchKernel", "-Wl,--export-dynamic"]
    obj = kind + ".o"
    subprocess.run(
        [
            "mpicxx",
            "-DOMPI_SKIP_MPICXX",
            "-O2",
            "-std=c++17",
            "-I/usr/local/cuda/include",
            "-c",
            Path(__file__).resolve().with_name("probe.cpp"),
            "-o",
            obj,
            *(["-DM4_TRACE"] if kind == "trace" else []),
        ],
        check=True,
        cwd=folder,
    )
    subprocess.run([*args[:1], *extra, obj, *args[1:]], check=True, cwd=folder)


if __name__ == "__main__":
    for target in sys.argv[1:]:
        for mode in ("timer", "trace"):
            link(target, mode)
            print(target, mode, flush=True)
