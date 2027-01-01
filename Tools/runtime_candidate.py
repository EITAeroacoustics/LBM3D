"""Build and verify out-of-tree Ninja runtime candidates before reuse."""

import argparse
from contextlib import ExitStack
import hashlib
import json
from pathlib import Path
import shlex
import subprocess
import sys

if __package__:
    from .incremental_build import locked_build
else:
    from incremental_build import locked_build

ROOT = Path(__file__).resolve().parents[1]
RECORD = "runtime-candidate.json"
R2_TARGET = "fwh_archive_contract"
PROGRAMS = {
    "cpu": ("exaflow_preprocess", "exaflow_fwh_pack", "lbm3d_layout"),
    "gpu": ("exaflow",),
    "hooks": ("exaflow", "Tools/verification/lbm3d_compare_state"),
}


def digest(path):
    value = hashlib.sha256()
    with path.open("rb") as stream:
        for part in iter(lambda: stream.read(1024 * 1024), b""):
            value.update(part)
    return value.hexdigest()


def source_id(root):
    files = {
        path.relative_to(root).as_posix(): digest(path)
        for top in root.iterdir()
        if top.name not in {".git", ".ruff_cache", ".pytest_cache"}
        for path in ([top] if top.is_file() else top.rglob("*"))
        if path.is_file() and "__pycache__" not in path.parts
    }
    return hashlib.sha256(json.dumps(files, sort_keys=True).encode()).hexdigest()


def cache_values(root):
    return {
        line.split(":", 1)[0]: line.partition("=")[2]
        for line in (root / "CMakeCache.txt").read_text().splitlines()
        if line and not line.startswith(("#", "//")) and "=" in line
    }


def role_for(cache):
    if cache.get("LBM_CPU_SOLVER", "OFF") != "OFF":
        raise ValueError("The CUDA runtime bundle requires LBM_CPU_SOLVER=OFF")
    cpu = cache["LBM_PREPROCESS_ONLY"] == "ON"
    flags = {"LBM_PREPROCESS_ONLY": "ON" if cpu else "OFF"}
    if cpu:
        flags["LBM_BUILD_BENCHMARK_CASES"] = "ON"
        flags["LBM_NATIVE_CASE_FIELDS"] = "OFF"
    else:
        flags["LBM_DISTRIBUTION_FP32"] = "ON"
        flags["LBM_NATIVE_AA_CHECKPOINT"] = "OFF"
        flags["LBM_ENABLE_TEST_HOOKS"] = (
            "ON" if cache["LBM_ENABLE_TEST_HOOKS"] == "ON" else "OFF"
        )
    for key, value in flags.items():
        if cache[key] != value:
            raise ValueError(f"Expected {key}={value}")
    return (
        "cpu" if cpu else ("hooks" if cache["LBM_ENABLE_TEST_HOOKS"] == "ON" else "gpu")
    )


def configuration(root, cache):
    paths = {
        root / "CMakeCache.txt",
        root / "build.ninja",
        root / "CMakeFiles/rules.ninja",
    }
    # R2 can configure a separate CPU project below a CUDA build.
    # Include only install scripts owned by this CMake project.
    for script in root.rglob("cmake_install.cmake"):
        owner = next(
            folder for folder in script.parents if (folder / "CMakeCache.txt").is_file()
        )
        if owner == root:
            paths.add(script)
    for key in (
        "CMAKE_COMMAND",
        "CMAKE_MAKE_PROGRAM",
        "CMAKE_C_COMPILER",
        "CMAKE_CXX_COMPILER",
        "CMAKE_CUDA_COMPILER",
        "CMAKE_AR",
        "CMAKE_RANLIB",
        "CMAKE_LINKER",
    ):
        if cache.get(key):
            paths.add(Path(cache[key]))
    for key in ("AMReX_DIR", "HDF5_DIR"):
        paths.update(Path(cache[key]).rglob("*.cmake"))
    if cache.get("LBM_EB2_INCLUDE_DIR"):
        paths.update(Path(cache["LBM_EB2_INCLUDE_DIR"]).glob("AMReX_EB2_IF_*.H"))
    return {str(path): digest(path) for path in sorted(paths)}


def dependencies(root, cache, targets):
    # Include compiler-reported headers and the absolute link inputs.
    def ninja(*args):
        return subprocess.check_output(
            [cache["CMAKE_MAKE_PROGRAM"], "-t", *args], cwd=root, text=True
        ).splitlines()

    paths = {root / line.strip() for line in ninja("deps") if line.startswith("    ")}
    for command in ninja("commands", *targets):
        for arg in shlex.split(command):
            if arg.startswith("/") and Path(arg).is_file():
                paths.add(Path(arg))
    source = Path(cache["CMAKE_HOME_DIRECTORY"])
    return {str(p): digest(p) for p in sorted(paths) if not p.is_relative_to(source)}


def create(root, jobs, options, with_r2):
    if root.is_relative_to(ROOT):
        raise ValueError("Use a new build directory outside the source tree")
    if jobs < 1 or any(not option.startswith("-D") for option in options):
        raise ValueError("Expected positive jobs and -D CMake definitions")
    source = source_id(ROOT)
    root.mkdir()
    with locked_build(root) as build:
        subprocess.run(
            ["cmake", "-S", ROOT, "-B", root, "-G", "Ninja", *options], check=True
        )
        cache = cache_values(root)
        role = role_for(cache)
        config = configuration(root, cache)
        targets = PROGRAMS[role]
        if with_r2:
            if role != "cpu":
                raise ValueError("--with-r2 requires a CPU build")
            targets += (R2_TARGET,)
        build(targets, jobs)
        if config != configuration(root, cache) or source != source_id(ROOT):
            raise ValueError("Inputs changed during build")
        record = dict(
            source=source,
            role=role,
            configuration=config,
            dependencies=dependencies(root, cache, targets),
            programs={name: digest(root / name) for name in targets},
        )
        (root / RECORD).write_text(json.dumps(record, indent=2, sort_keys=True) + "\n")


def verify(root, role, source, *, require_r2=False):
    record = json.loads((root / RECORD).read_text())
    cache = cache_values(root)
    if role_for(cache) != role or record["role"] != role or record["source"] != source:
        raise ValueError(f"Wrong candidate or role in {root}")
    origin = Path(cache["CMAKE_HOME_DIRECTORY"])
    if origin != ROOT and source_id(origin) != source:
        raise ValueError(f"Source changed for {root}")
    if record["configuration"] != configuration(root, cache):
        raise ValueError(f"Configuration or toolchain changed in {root}")
    for path, expected in record["dependencies"].items():
        if digest(Path(path)) != expected:
            raise ValueError(f"Dependency changed: {path}")
    required = PROGRAMS[role]
    if require_r2:
        if R2_TARGET not in record["programs"]:
            raise ValueError("CPU candidate was not built with --with-r2")
        required += (R2_TARGET,)
    for name in required:
        if digest(root / name) != record["programs"][name]:
            raise ValueError(f"Program changed: {root / name}")
    return cache


def check(builds, output=None):
    with ExitStack() as locks:
        source = source_id(ROOT)
        for role, root in zip(PROGRAMS, builds, strict=True):
            locks.enter_context(locked_build(root))
            verify(root, role, source)
        if output is not None:
            output.mkdir()
            prefix = output / "exaflow"
            for role, root in zip(PROGRAMS, builds, strict=True):
                component = "Verification" if role == "hooks" else "Runtime"
                subprocess.run(
                    [
                        "cmake",
                        "--install",
                        root,
                        "--component",
                        component,
                        "--prefix",
                        prefix,
                    ],
                    check=True,
                )
            (prefix / "candidate.txt").write_text(
                f"source {source}\n"
                + "".join(
                    f"{role} {digest(root / RECORD)}\n"
                    for role, root in zip(PROGRAMS, builds, strict=True)
                )
            )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    build = commands.add_parser("build")
    build.add_argument(
        "--with-r2", action="store_true", help="also build the CPU FW-H archive fixture"
    )
    build.add_argument("directory", type=Path)
    build.add_argument("-j", type=int, required=True)
    build.add_argument("options", nargs=argparse.REMAINDER)
    for name in ("check", "install"):
        command = commands.add_parser(name)
        command.add_argument("builds", nargs=3, type=Path)
        if name == "install":
            command.add_argument("output", type=Path)
    args = parser.parse_args()
    if args.command == "build":
        create(args.directory.resolve(), args.j, args.options, args.with_r2)
    else:
        check(
            [path.resolve(strict=True) for path in args.builds],
            getattr(args, "output", None),
        )


if __name__ == "__main__":
    try:
        main()
    except (
        OSError,
        ValueError,
        KeyError,
        RuntimeError,
        subprocess.CalledProcessError,
    ) as exc:
        sys.exit(f"Runtime candidate rejected: {exc}")
