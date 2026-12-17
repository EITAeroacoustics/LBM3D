"""F1 CPU geometry checks. The test target takes a candidate level and block size."""

import argparse
import math
import os
import subprocess
import tempfile
from pathlib import Path

BASE = """case.type = uniform
package.directory = unused
domain.lower_corner = 0 0 0
domain.upper_corner = 32 32 32
grid.cell_counts = 32 32 32
initial.density = 1
initial.velocity = 0 0 0
boundary.x_min.type = periodic
boundary.x_max.type = periodic
boundary.y_min.type = periodic
boundary.y_max.type = periodic
boundary.z_min.type = periodic
boundary.z_max.type = periodic
"""

ELLIPSOID = "1-(x-16.3)^2/144-(y-16.2)^2/81-(z-16.4)^2/36"
BALL = "16-(x-8.3)^2-(y-16.3)^2-(z-16.3)^2"
TWO = f"max({BALL},{BALL.replace('8.3', '24.3')})"
TORUS = "9-(sqrt((x-16.3)^2+(y-16.3)^2)-8)^2-(z-16.3)^2"


def surface(name, kind, **settings):
    return "".join(
        f"fwh.surface.{name}.{key} = {value}\n"
        for key, value in {"type": kind, **settings}.items()
    )


def matrix():
    specs = {
        "box": ("box", dict(lower_corner="4.1 4.9 6.2", upper_corner="28.1 27.2 25.9")),
        "sphere": ("sphere", dict(center="16.3 16.3 16.3", radius=12)),
        "tube": (
            "cylinder",
            dict(center="16.3 16.3 16", axis="z", radius=12, length=24.2),
        ),
        "oval": ("implicit", dict(expression=f'"{ELLIPSOID}"')),
    }
    return "".join(
        surface(name + suffix, kind, cut_scale=scale, **args)
        for name, (kind, args) in specs.items()
        for suffix, scale in [("", "cell"), ("_half", "half_cell")]
    )


def check(condition, reason):
    if not condition:
        raise AssertionError(reason)


def run(
    options,
    folder,
    settings,
    ranks=1,
    block=16,
    level=0,
    base=BASE,
    error=None,
    x_low_shift=0,
):
    path = folder / "preprocess.inputs"
    path.write_text(base + settings, encoding="utf-8")
    command = [
        options.mpiexec,
        "-n",
        str(ranks),
        str(options.binary),
        str(path),
        str(level),
        str(block),
        str(x_low_shift),
    ]
    result = subprocess.run(
        command,
        cwd=folder,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        timeout=90,
        env={**os.environ, "OMP_NUM_THREADS": str(options.threads)},
    )
    if error:
        check(
            result.returncode != 0
            and "FWH_ERROR" in result.stdout
            and error in result.stdout,
            f"expected {error}\n{result.stdout}",
        )
        return {}
    check(result.returncode == 0, result.stdout)
    rows = {}
    for line in result.stdout.splitlines():
        if not line.startswith("FWH "):
            continue
        _, name, count, area, digest, used, *values = line.split()
        rows[name] = dict(
            count=int(count),
            area=float(area),
            digest=digest,
            used=int(used),
            patches=list(map(int, values[:6])),
            requested=list(map(float, values[6:12])),
            actual=list(map(float, values[12:18])),
            shift=list(map(float, values[18:24])),
            z_span=list(map(float, values[24:26])),
        )
    return rows


def check_matrix(options, folder):
    # Independent EB2 26.11 reference counts for the fixed F0 lattice.
    counts = {
        "box": 2896,
        "tube": 3304,
        "sphere": 2708,
        "oval": 1469,
        "box_half": 11584,
        "tube_half": 13030,
        "sphere_half": 10862,
        "oval_half": 5872,
    }
    reference = None
    for ranks, block in [(1, 32), (2, 16), (4, 16), (4, 8)]:
        rows = run(options, folder, matrix(), ranks, block)
        check(set(rows) == set(counts), rows)
        for name, expected in counts.items():
            row = rows[name]
            check(row["count"] == expected and sum(row["patches"]) == expected, row)
            check(row["used"] == ranks, row)
            if reference:
                check(
                    row["digest"] == reference[name]["digest"],
                    f"layout drift {name}: {row}",
                )
                check(
                    math.isclose(row["area"], reference[name]["area"], rel_tol=1.0e-12),
                    row,
                )
        for suffix, scale in [("", 1), ("_half", 4)]:
            box = rows["box" + suffix]
            check(box["area"] == 2896 and box["actual"] == [4, 5, 6, 28, 27, 26], box)
            check(
                box["patches"] == [scale * k for k in (440, 440, 480, 480, 528, 528)],
                box,
            )
            tube = rows["tube" + suffix]
            check(
                all(
                    math.isclose(a, b, abs_tol=1e-12)
                    for a, b in zip(tube["z_span"], [4, 28], strict=True)
                ),
                tube,
            )
            check(
                tube["actual"][2::3] == [4, 28] and tube["shift"][0:2] == [0, 0], tube
            )
            check(tube["patches"][1] == tube["patches"][2] > 0, tube)
            check(math.isclose(tube["area"], 864 * math.pi, rel_tol=0.003), tube)
            sphere = rows["sphere" + suffix]
            check(math.isclose(sphere["area"], 576 * math.pi, rel_tol=0.003), sphere)
            check(
                sphere["shift"] == [0] * 6
                and rows["oval" + suffix]["shift"] == [0] * 6,
                rows,
            )
        reference = rows
        print(
            "PASS matrix",
            ranks,
            "rank(s), block",
            block,
            "facets",
            sum(counts.values()),
            flush=True,
        )


def check_cases(options, folder):
    region = dict(lower_corner="1.1 8 8", upper_corner="15.4 24 24")
    subset = surface("one", "implicit", expression=TWO, **region)
    single = surface("one", "implicit", expression=BALL)
    group = single + surface("ring", "implicit", expression=TORUS)
    group += surface("tiny", "sphere", center="6.3 6.3 6.3", radius=3)
    group += surface("right", "implicit", expression=BALL.replace("8.3", "24.3"))
    group += surface(
        "raw",
        "implicit",
        expression="min(10-abs(x-16.3),min(9-abs(y-16.3),8-abs(z-16.3)))",
    )
    group += surface(
        "rawtube",
        "implicit",
        expression="min(12.1-abs(z-16),144-(x-16.3)^2-(y-16.3)^2)",
    )
    group += surface(
        "ax", "cylinder", axis="x", center="16 16.3 16.3", length=24, radius=12
    )
    group += surface(
        "ay", "cylinder", axis="y", center="16.3 16 16.3", length=24, radius=12
    )
    group += surface("coincident", "implicit", expression=BALL)
    group += surface("nodes", "implicit", expression="100-(x-16)^2-(y-16)^2-(z-16)^2")
    for ranks in (1, 2, 4):
        rows = run(options, folder, group, ranks)
        match = run(options, folder, subset, ranks)["one"]
        check(
            rows["one"]["digest"] == match["digest"] == rows["coincident"]["digest"],
            rows,
        )
        check(rows["nodes"]["count"] == 1856, rows)
        check(rows["ring"]["count"] > 0 and rows["tiny"]["used"] == 1, rows)
        check(rows["ax"]["count"] == rows["ay"]["count"] == 3304, rows)
        check(
            rows["rawtube"]["shift"] == [0] * 6
            and all(
                math.isclose(a, b, abs_tol=1e-12)
                for a, b in zip(rows["rawtube"]["z_span"], [3.9, 28.1], strict=True)
            ),
            rows,
        )
        check(rows["raw"]["shift"] == [0] * 6 and rows["raw"]["area"] < 1936, rows)
        run(
            options,
            folder,
            surface("two", "implicit", expression=TWO),
            ranks,
            error="components=2",
        )
        touch = "max(16-(x-12)^2-(y-16)^2-(z-16)^2,16-(x-20)^2-(y-16)^2-(z-16)^2)"
        run(
            options,
            folder,
            surface("touch", "implicit", expression=touch),
            ranks,
            error="point contact",
        )
    base = BASE.replace(
        "0 0 0\ndomain.upper_corner = 32 32 32",
        "-16 -16 -16\ndomain.upper_corner = 16 16 16",
    )
    shifted = run(
        options,
        folder,
        surface(
            "tie", "box", lower_corner="-9.5 -6.5 -5.5", upper_corner="4.5 6.5 10.5"
        ),
        base=base,
    )["tie"]
    check(shifted["shift"] == [-0.5] * 6, shifted)
    shared = surface(
        "shared", "box", lower_corner="12.3 12 12", upper_corner="16.3 16 16"
    )
    for shift, expected in [(0, 12.25), (2, 12)]:
        row = run(options, folder, shared, 4, 32, 2, x_low_shift=shift)["shared"]
        check(row["actual"] == [expected, 12, 12, 16.25, 16, 16], row)
    refined = surface(
        "near", "box", lower_corner="12.05 12 12", upper_corner="16 16 16"
    )
    refined += surface(
        "fine",
        "box",
        lower_corner="12 12 12",
        upper_corner="16 16 16",
        cut_scale="half_cell",
    )
    rows = run(options, folder, refined, 4, 32, 2)
    check(rows["near"]["count"] == 1536 and rows["fine"]["count"] == 6144, rows)
    check(rows["near"]["area"] == rows["fine"]["area"] == 96.0, rows)
    print(
        "PASS search, torus, disconnected surfaces, empty ranks, axes, ties, L2",
        flush=True,
    )


def check_refusals(options, folder):
    tests = [
        (
            surface("bad", "box", lower_corner="2 4 5", upper_corner="2.1 9 10"),
            "collapsed",
        ),
        (
            surface(
                "bad", "cylinder", axis="q", center="16 16 16", radius=3, length=10
            ),
            "x, y or z",
        ),
        (surface("bad", "sphere", center="16 16 16", radius=-1), "positive"),
        (surface("bad", "sphere", center="16 16 16", radius=3, axis="y"), "inactive"),
        (surface("bad", "implicit", expression="x+unknown"), "unknown"),
        (surface("bad", "implicit", expression="sqrt(-1)-5"), "non-finite"),
        (surface("bad", "implicit", expression="-1"), "empty"),
        (
            surface("bad", "implicit", expression=BALL, lower_corner="1 2 3"),
            "upper_corner",
        ),
        (
            surface(
                "bad",
                "implicit",
                expression=BALL,
                lower_corner="-1 0 0",
                upper_corner="18 24 24",
            ),
            "bounds",
        ),
        (
            surface("bad", "implicit", expression="64-(x-8)^2-(y-16)^2-(z-16)^2"),
            "boundary",
        ),
        (
            surface(
                "bad",
                "implicit",
                expression=BALL,
                lower_corner="7 8 8",
                upper_corner="15 24 24",
            ),
            "boundary",
        ),
        (surface("bad", "implicit", expression=BALL, cut_scale="merge"), "half_cell"),
        (surface("bad", "implicit", expression=BALL, merge="cell"), "inactive"),
        (surface("bad", "implicit", expression=BALL) * 2, "duplicate"),
    ]
    for settings, reason in tests:
        run(options, folder, settings, 2, error=reason)
    print("PASS", len(tests), "rejections")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("binary", type=Path)
    parser.add_argument("--mpiexec", default="mpiexec")
    parser.add_argument("--threads", type=int, default=1)
    options = parser.parse_args()
    options.binary = options.binary.resolve(strict=True)
    with tempfile.TemporaryDirectory() as temp:
        folder = Path(temp)
        check_matrix(options, folder)
        check_cases(options, folder)
        check_refusals(options, folder)
        check(not (folder / "unused").exists(), "geometry test wrote a package")


if __name__ == "__main__":
    main()
