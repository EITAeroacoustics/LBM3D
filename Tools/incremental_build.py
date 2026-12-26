"""Serialize project builds and detect lost Ninja compiler dependencies."""

import argparse
from contextlib import contextmanager
import fcntl
from functools import partial
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import time


def ninja_program(root):
    cache = (root / "CMakeCache.txt").read_text().splitlines()
    if "CMAKE_GENERATOR:INTERNAL=Ninja" not in cache:
        return None
    for line in cache:
        if line.startswith("CMAKE_MAKE_PROGRAM:"):
            return line.partition("=")[2]
    raise RuntimeError("Ninja executable missing from CMake cache")


STATE = ".exaflow-deps-v1.json"


def dependency_snapshot(root, ninja, started=None):
    """Fingerprint each consumer independently, reading shared inputs once."""
    output = subprocess.check_output([ninja, "-t", "deps"], cwd=root, text=True)
    inputs = {}
    objects = {}
    newer = set()
    for block in output.split("\n\n"):
        header, _, body = block.partition("\n")
        match = re.fullmatch(r"(.+\.o): #deps (\d+), .*\(VALID\)", header)
        if not match:
            continue
        name = match[1]
        path = root / name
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
        stamp = path.stat().st_mtime_ns
        lines = body.splitlines()
        if not lines or len(lines) != int(match[2]):
            objects[name] = None
            continue
        digest = hashlib.sha256()
        for line in lines:
            dep = line.removeprefix("    ")
            if dep not in inputs:
                source = root / dep
                try:
                    data = hashlib.sha256(source.read_bytes()).digest()
                    info = source.stat()
                    # Reject source sync during compilation, including initial
                    # builds with no prior dependency list. CMake may generate
                    # headers inside the build tree as part of the same build.
                    if (
                        started is not None
                        and info.st_ctime_ns > started
                        and not source.is_relative_to(root)
                    ):
                        inputs[dep] = None
                    else:
                        inputs[dep] = info.st_mtime_ns, data
                except FileNotFoundError:
                    inputs[dep] = None
            if inputs[dep] is None:
                objects[name] = None
                break
            modified, data = inputs[dep]
            if modified > stamp:
                newer.add(name)
            digest.update(os.fsencode(dep) + b"\0" + data)
        else:
            objects[name] = [stamp, digest.hexdigest()]
    return objects, newer


def audit_before(root, ninja, preview):
    state = root / STATE
    previous = json.loads(state.read_text()) if state.exists() else {}
    current, newer = dependency_snapshot(root, ninja)
    for name, record in current.items():
        if record and previous.get(name) == record:
            continue
        if preview:
            if record and name in newer:
                continue  # Ninja can show this rebuild without our intervention.
            raise RuntimeError(
                f"Run a real build first, unverified dependencies: {name}"
            )
        # Invalidate all stale consumers before updating any shared header hash.
        # Ninja will rebuild only those needed by the requested targets.
        print(
            f"Invalidating object with unverified dependencies: {name}", file=sys.stderr
        )
        (root / name).unlink()
        current[name] = None
    return current, previous


def audit_after(root, ninja, started, before, previous):
    current, _ = dependency_snapshot(root, ninja, started)
    valid = {}
    for name, record in current.items():
        old = before.get(name)
        if record and (not old or old[0] != record[0] or old == record):
            valid[name] = record
    if valid == current == previous:
        return
    # A lost depfile rejects the build, but does not invalidate unrelated objects.
    with tempfile.NamedTemporaryFile(mode="w", dir=root, delete=False) as tmp:
        json.dump(valid, tmp, sort_keys=True)
    os.replace(tmp.name, root / STATE)
    invalid = current.keys() - valid.keys()
    if invalid:
        raise RuntimeError(
            f"Build rejected, missing or changed dependencies: {sorted(invalid)}"
        )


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
        started = time.time_ns()
        before, previous = audit_before(root, ninja, preview)
    subprocess.run(command, check=True, timeout=timeout)
    if ninja and not preview:
        audit_after(root, ninja, started, before, previous)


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
