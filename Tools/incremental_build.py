"""Serialize project builds and detect lost Ninja compiler dependencies."""

import argparse
from contextlib import contextmanager
import fcntl
from functools import partial
import os
from pathlib import Path
import re
import subprocess
import sys


def ninja_program(root):
    cache = (root / "CMakeCache.txt").read_text().splitlines()
    if "CMAKE_GENERATOR:INTERNAL=Ninja" not in cache:
        return None
    for line in cache:
        if line.startswith("CMAKE_MAKE_PROGRAM:"):
            return line.partition("=")[2]
    raise RuntimeError("Ninja executable missing from CMake cache")


def empty_objects(root, ninja):
    # Query the configured tool, never decode the binary deps log ourselves.
    output = subprocess.check_output([ninja, "-t", "deps"], cwd=root, text=True)
    objects = []
    for line in output.splitlines():
        match = re.fullmatch(r"(.+\.o): #deps 0, .*\(VALID\)", line)
        if not match:
            continue
        path = root / match[1]
        if not path.exists():
            continue
        relative = path.resolve().relative_to(root)
        if (
            path.is_symlink()
            or not path.is_file()
            or "CMakeFiles" not in relative.parts
            or not any(part.endswith(".dir") for part in relative.parts)
        ):
            raise RuntimeError(f"Cannot invalidate unrecognized object {path}")
        objects.append(path)
    return objects


class BuildBusyError(RuntimeError):
    pass


@contextmanager
def locked_build(root):
    """Hold the directory lock across configuration, audit and build."""
    root = root.resolve(strict=True)
    fd = os.open(root, os.O_RDONLY | os.O_DIRECTORY)
    try:
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise BuildBusyError(f"Build directory busy: {root}") from exc
        yield partial(_build, root)
    finally:
        os.close(fd)


def _build(root, targets, jobs=None, preview=False, *, timeout=None):
    ninja = ninja_program(root)
    command = ["cmake", "--build", str(root)]
    if jobs:
        command.extend(["--parallel", str(jobs)])
    if targets:
        command.extend(["--target", *targets])
    if preview:
        if not ninja:
            raise RuntimeError("Preview requires the Ninja generator")
        command.extend(["--", "-n", "-d", "keepdepfile"])
    if ninja:
        missing = empty_objects(root, ninja)
        if preview and missing:
            raise RuntimeError(
                f"Run a real build first, missing dependencies: {missing}"
            )
        for path in missing:
            # An empty record can be VALID even when a header changed. Only
            # invalidate generated objects. Ninja rebuilds requested consumers.
            print(f"Invalidating object without dependencies: {path}", file=sys.stderr)
            path.unlink()
    subprocess.run(command, check=True, timeout=timeout)
    if ninja and not preview:
        missing = empty_objects(root, ninja)
        if missing:
            raise RuntimeError(f"Build rejected, missing dependencies: {missing}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("targets", nargs="*")
    parser.add_argument("-j", "--jobs", type=int)
    parser.add_argument("--preview", action="store_true")
    args = parser.parse_intermixed_args()
    if args.jobs is not None and args.jobs < 1:
        parser.error("jobs must be positive")
    if any(target.startswith("-") for target in args.targets):
        parser.error("expected target names")
    try:
        with locked_build(args.directory) as build:
            build(args.targets, args.jobs, args.preview)
    except BuildBusyError as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, RuntimeError, subprocess.CalledProcessError) as exc:
        sys.exit(str(exc))
