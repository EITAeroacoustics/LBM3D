"""Recreate the historical C2 input in a fresh directory, never in production."""

import argparse
import os
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

HERE = Path(__file__).resolve().parent
BASE = "935f171807764d6025f4fef2bdf0dee91089139b"


def restore(target):
    target.mkdir()
    # Archive by object ID. The current checkout may already include LES changes.
    with TemporaryDirectory() as scratch:
        archive = Path(scratch) / "base.tar"
        subprocess.run(
            ["git", "archive", "--output", archive, BASE],
            cwd=HERE.parents[2],
            check=True,
        )
        subprocess.run(["tar", "-xf", archive, "-C", target], check=True)
    apply(target, HERE / "c2.patch")


def apply(target, patch, *flags):
    subprocess.run(
        ["git", "apply", "--whitespace=error", *flags, patch],
        cwd=target,
        check=True,
        env={"PATH": os.environ["PATH"], "GIT_CEILING_DIRECTORIES": str(target.parent)},
    )


def variants():
    yield from ((HERE / f"{name}.patch",) for name in ("entropy", "ports", "paired"))
    hydro = HERE / "Hydro"
    yield (HERE / "paired.patch", hydro / "q2.patch")
    for name in ("boost", "eq2", "h6e", "fixture"):
        yield (hydro / f"{name}.patch",)
    pressure = HERE.parent / "Pressure"
    for chain in (
        "fixture",
        "pal",
        "fd",
        "extra",
        "relative",
        "zou",
        "outward",
        "outward storage",
        "outward guard",
        "mixed",
        "mixed mixed-storage",
        "mixed unit",
        "mixed unit unit-storage",
        "spin",
        "outward spin",
        "mixed spin",
        "mixed mixed-storage spin",
    ):
        yield tuple(pressure / f"{name}.patch" for name in chain.split())


def check():
    with TemporaryDirectory() as scratch:
        base = Path(scratch) / "c2"
        restore(base)
        for chain in variants():
            for patch in chain:
                apply(base, patch)
            for patch in reversed(chain):
                apply(base, patch, "--reverse")
            print("C2 replay:", *(p.relative_to(HERE.parent) for p in chain))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--export", type=Path, help="new directory for the C2 source")
    args = parser.parse_args()
    if args.export:
        restore(args.export.resolve())
    else:
        check()
