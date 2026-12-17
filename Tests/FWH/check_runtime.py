"""E4 production audit for the two Ninja builds and a clean Runtime prefix."""

import argparse
import hashlib
from pathlib import Path
import subprocess


ROOT = Path(__file__).resolve().parents[2]


def require(ok, message):
    if not ok:
        raise ValueError(message)


def digest(path):
    result = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            result.update(chunk)
    return result.hexdigest()


def audit(args):
    expected = {}
    for line in args.manifest.read_text().splitlines():
        value, name = line.split("  ", 1)
        path = (ROOT / name).resolve()
        require(path.is_relative_to(ROOT) and path not in expected, name)
        require(digest(path) == value, "candidate mismatch " + name)
        expected[path] = value
    print("candidate", len(expected))
    installed = set()
    libraries = []
    for build, cpu in [(args.cpu, True), (args.prod, False)]:
        cache = {}
        for line in (build / "CMakeCache.txt").read_text().splitlines():
            if "=" in line and not line.startswith(("#", "//")):
                key, value = line.split("=", 1)
                cache[key.split(":")[0]] = value
        for key, value in dict(
            CMAKE_BUILD_TYPE="Release",
            LBM_DISTRIBUTION_FP32="ON",
            LBM_ENABLE_TEST_HOOKS="OFF",
            LBM_PREPROCESS_ONLY="ON" if cpu else "OFF",
            HDF5_IS_PARALLEL="TRUE",
        ).items():
            require(cache.get(key) == value, f"{build} requires {key}={value}")
        require(Path(cache["CMAKE_HOME_DIRECTORY"]).resolve() == ROOT, build)
        libraries.append(Path(cache["AMReX_DIR"]).resolve())
        deps = subprocess.check_output(["ninja", "-C", build, "-t", "deps"], text=True)
        files = {
            Path(line.strip()).resolve()
            for line in deps.splitlines()
            if line.strip().startswith(str(ROOT) + "/")
        }
        require(
            files and files <= expected.keys(),
            f"{build} undeclared or missing Ninja deps {files - expected.keys()}",
        )
        print(build, "project dependencies", len(files), libraries[-1])
        for line in (build / "install_manifest_Runtime.txt").read_text().splitlines():
            installed.add(Path(line).relative_to(args.runtime.resolve()))
    require(libraries[0] != libraries[1], "shared AMReX installation")
    files = {
        p.relative_to(args.runtime) for p in args.runtime.rglob("*") if p.is_file()
    }
    require(files == installed, f"Runtime differences {files ^ installed}")
    for exe in ("lbm3d", "lbm3d_preprocess", "lbm3d_post"):
        require(Path("bin", exe) in files, exe)
    for p in (ROOT / "Examples/FWH").iterdir():
        if p.is_file() and p.name != ".DS_Store":
            require(Path("share/lbm3d/FWH", p.name) in files, p)
    require(Path("share/lbm3d/Tools/read_fwh.py") in files, "missing reader")
    lines = []
    for name in sorted(files):
        value = digest(args.runtime / name)
        if name.parts[0] == "share":
            rel = name.relative_to("share/lbm3d")
            src = ROOT / rel if rel.parts[0] == "Tools" else ROOT / "Examples" / rel
            require(expected.get(src) == value, f"installed file mismatch {name}")
        lines.append(f"{value}  {name}\n")
    args.output.write_text("".join(lines))
    print("PASS Runtime", len(lines))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("manifest", "cpu", "prod", "runtime", "output"):
        parser.add_argument(name, type=Path)
    audit(parser.parse_args())
