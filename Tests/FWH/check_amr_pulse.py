"""Matched two-level and uniform AA pulse tests using production FW-H I/O."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import h5py
import numpy as np

from check_geometry import check
from check_pulse import (
    BINS,
    POSITIONS,
    Support,
    generate,
    integrate,
    observer,
    samples,
    summarize,
    cells,
    relative,
    METHODS,
)

SIZES = (64, 96, 128)
REGIONS = {
    "cube": ((5.5,) * 3, (10.5,) * 3),
    "ball": ((10.5, 7.5, 7.5), (11, 8.5, 8.5)),
}


def receiver_delta(folder, uniform, key):
    # Paired discretization difference, normalized by the uniform solution.
    result = {}
    for method in METHODS:
        with (
            h5py.File(folder / (method + ".h5")) as h,
            h5py.File(uniform / (method + ".h5")) as u,
        ):
            a, b = h[key], u[key]
            if method == "frequency":
                values, ref = [
                    g["p_total_real"][:] + 1j * g["p_total_imag"][:] for g in (a, b)
                ]
            else:
                check(
                    np.array_equal(a["time"][:], b["time"][:]),
                    "mismatched receiver clocks",
                )
                values, ref = a["p_total"][:], b["p_total"][:]
            result[method] = relative(values - ref, ref)
    return result


def exercise(args, n, folder):
    uniform = folder / "uniform"
    uniform.mkdir()
    generate(uniform, args, n)
    integrate(uniform, args)
    results = {}
    for name, region in REGIONS.items():
        work = folder / name
        work.mkdir()
        generate(work, args, n, faces=(name,), region=region)
        bounds = np.loadtxt(work / "refined.txt", dtype=int).T
        check(np.array_equal(bounds * 8 / n, region), ("refinement bounds", bounds))
        support = Support(work, n)
        check(
            not np.any(
                np.all(
                    (support.nodes * 2 >= bounds[0]) & (support.nodes * 2 < bounds[1]),
                    axis=1,
                )
            ),
            "covered stencil",
        )
        with (
            h5py.File(work / "pulse/wave/geometry.h5") as h,
            h5py.File(uniform / "pulse/wave/geometry.h5") as ref,
        ):
            check(h.attrs["level"] == 0 and h.attrs["level_dt"] == 16 / n, "L0 clock")
            for field in ("centroid", "area", "surfel_id"):
                path = f"surfaces/{name}/{field}"
                check(np.array_equal(h[path][:], ref[path][:]), path)
        integrate(work, args)
        row = {name: samples(work, name, n, args.stream, support)}
        check(support.used.all(), "incomplete support")
        if name == "ball":
            row["cap"] = samples(work, name, n, args.stream, support, cap=True)
            baseline = Support(uniform, n)
            row["uniform_cap"] = samples(
                uniform, name, n, args.stream, baseline, cap=True
            )
            del baseline
        del support
        # The on-axis probe at x=12+h/2 stays in uncovered L0 for both layouts.
        row["cells"] = {
            k: v for k, v in cells(work, n, args.stream).items() if k.startswith("axis")
        }
        for i, pos in enumerate(args.positions):
            key = f"{name}/{i}"
            row[key] = observer(work, key, n, pos, args.stream)
            row[key]["vs_uniform"] = receiver_delta(work, uniform, key)
            row["uniform/" + key] = observer(uniform, key, n, pos, args.stream)
        results[name] = row
        print(
            args.stream,
            n,
            name,
            row[name]["support_p"],
            row[name]["sample_p"],
            row[name + "/0"]["central4_wave"],
            flush=True,
        )
    return results


def verify(report):
    # Check each receiver, field and layout independently. A favorable fit
    # must not hide an increase on either adjacent pair of grids.
    failed = []
    for medium in ("still", "flow"):
        case = report[medium]
        for name in REGIONS:
            for key, item in case["summary"][name].items():
                if not np.all(np.array(item["orders"]) > 0):
                    failed.append((medium, name, key, item))
        for row in case["results"]:
            for key in ("interp_p", "interp_u"):
                check(
                    row["ball"]["cap"][key] == row["ball"]["uniform_cap"][key],
                    ("different analytical cap", medium, key),
                )
    check(not failed, ("non-monotone AMR convergence", failed))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for k in ("preprocess", "solver", "post", "output"):
        parser.add_argument("--" + k, type=Path, required=True)
    args = parser.parse_args()
    for k in ("preprocess", "solver", "post"):
        setattr(args, k, getattr(args, k).resolve())
    report = dict(grids=SIZES, regions=REGIONS, bins=BINS.tolist(), ratio=2)
    for medium in ("still", "flow"):
        args.convected = medium == "flow"
        args.stream = 0.04 if args.convected else 0.0
        args.positions = (
            np.vstack((POSITIONS, [[-8, 8, 8], [8, 24, 8]]))
            if args.convected
            else POSITIONS
        )
        case = dict(
            stream=args.stream,
            positions=args.positions.tolist(),
            results=[],
            summary={},
        )
        report[medium] = case
        for n in SIZES:
            with TemporaryDirectory() as tmp:
                case["results"].append(exercise(args, n, Path(tmp)))
        for name in REGIONS:
            summary = summarize([item[name] for item in case["results"]], SIZES)
            case["summary"][name] = summary
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    verify(report)


if __name__ == "__main__":
    main()
