"""Check fixed probe series cadence, AA parity, and MPI ownership."""

from __future__ import annotations

import argparse
import csv
import itertools
import os
import subprocess
import sys
from pathlib import Path


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
RANK_WRAPPER = ROOT / "Benchmarks/TGV3D/rank_gpu.py"
sys.path.insert(0, str(RANK_WRAPPER.parent))
from rank_gpu import selected_devices  # noqa: E402


def run(command: list[str], log: Path, env: dict[str, str]) -> None:
    with log.open("w") as stream:
        subprocess.run(
            command, env=env, stdout=stream, stderr=subprocess.STDOUT, check=True
        )


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def main() -> None:
    if not __debug__:
        raise RuntimeError("Verification requires enabled Python assertions")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("preprocess", type=Path)
    parser.add_argument("solver", type=Path)
    parser.add_argument("run_root", type=Path)
    parser.add_argument("--mpirun", default="mpirun")
    parser.add_argument(
        "--two-gpu",
        action="store_true",
        help="Limit the rank matrix to two allocated GPUs",
    )
    args = parser.parse_args()
    sizes = (1, 2) if args.two_gpu else (1, 2, 4)
    devices = selected_devices(os.environ, max(sizes), "0,1,2,3")
    env = dict(os.environ, LBM_GPU_MAP=",".join(devices))
    env.pop("DISPLAY", None)
    serial = dict(env, CUDA_VISIBLE_DEVICES=devices[0], LBM_GPU_MAP=devices[0])
    args.run_root = args.run_root.resolve()
    preprocess = args.preprocess.resolve(strict=True)
    solver = args.solver.resolve(strict=True)
    args.run_root.mkdir(parents=True, exist_ok=False)
    package = args.run_root / "package"
    probes = args.run_root / "probes.csv"
    probes.write_text("x,y,z\n0.5,0.5,0.5\n7.5,8.5,2.5\n15.5,8.5,8.5\n")
    refined_package = args.run_root / "refined_package"
    refined_probes = args.run_root / "refined_probes.csv"
    refined_probes.write_text("x,y,z\n0.5,0.5,0.5\n8.25,8.25,8.25\n")
    for case, suffix, extra in (
        (package, "", []),
        (
            refined_package,
            "_refined",
            ["refinement.n_levels=2", "refinement.level1.parent_boxes=4 4 4 11 11 11"],
        ),
    ):
        run(
            [
                str(preprocess),
                "case.kind=tgv",
                f"package.path={case}",
                "geometry.prob_lo=0 0 0",
                "geometry.prob_hi=16 16 16",
                "geometry.is_periodic=1 1 1",
                "amr.n_cell=16 16 16",
                "amr.max_level=0",
                "amr.max_grid_size=8",
                "amr.blocking_factor=8",
                *extra,
                "tgv.U0=0.02",
            ],
            args.run_root / f"preprocess{suffix}.log",
            dict(env, OMP_NUM_THREADS="1", CUDA_VISIBLE_DEVICES=""),
        )

    def solve(command, log, ranks):
        if ranks == 1:
            run(command, args.run_root / log, serial)
        else:
            run(
                [
                    args.mpirun,
                    "-np",
                    str(ranks),
                    sys.executable,
                    str(RANK_WRAPPER),
                    *command,
                ],
                args.run_root / log,
                env,
            )

    def history(case, points, series, steps, *, interval=1, final=None):
        command = [
            str(solver),
            f"package.path={case}",
            "physics.nu=0.06",
            f"max_step={steps}",
            "amrex.the_arena_init_size=0",
            "lbm3d.probe_groups=history",
            "lbm3d.probe.history.fields=rho ux uy uz",
            f"lbm3d.probe.history.input={points}",
            f"lbm3d.probe.history.output={series}",
        ]
        if interval != 1:
            command.append(f"lbm3d.probe.history.interval_steps={interval}")
        if final is not None:
            command.extend(
                [
                    f"lbm3d.sample_points_input={points}",
                    f"lbm3d.sample_points_output={final}",
                ]
            )
        return command

    def check_history(case, points, steps, expected, prefix, every_two):
        baseline = None
        count = len(expected) // steps
        for ranks in sizes:
            series = args.run_root / f"{prefix}series_r{ranks}.csv"
            final = args.run_root / f"{prefix}final_r{ranks}.csv"
            command = history(case, points, series, steps, final=final)
            # The serial reference can also check cadence. Other ranks still
            # run history alone, providing an independent byte comparison.
            if ranks == 1:
                command[command.index("lbm3d.probe_groups=history")] += " alternate"
                command.extend(
                    [
                        f"lbm3d.probe.alternate.input={points}",
                        f"lbm3d.probe.alternate.output={every_two}",
                        "lbm3d.probe.alternate.fields=rho ux uy uz",
                        "lbm3d.probe.alternate.interval_steps=2",
                    ]
                )
            solve(command, f"{prefix or 'solver_'}r{ranks}.log", ranks)
            assert not Path(f"{series}.partial").exists()
            rows = read_csv(series)
            assert [
                (int(r["level"]), int(r["level_step"]), float(r["time"])) for r in rows
            ] == expected
            assert [(int(r["coarse_step"]), int(r["point"])) for r in rows] == [
                (step, point) for step in range(1, steps + 1) for point in range(count)
            ]
            final_rows = read_csv(final)
            assert len(final_rows) == count
            for last, result in zip(rows[-count:], final_rows, strict=True):
                for field in ("rho", "ux", "uy", "uz"):
                    assert last[field] == result[field]
            content = series.read_bytes()
            if baseline is None:
                baseline = content
                # Keep the original log names for callers of the combined run.
                (args.run_root / f"{prefix}interval2.log").hardlink_to(
                    args.run_root / f"{prefix or 'solver_'}r1.log"
                )
                assert read_csv(every_two) == [
                    r for r in rows if int(r["coarse_step"]) % 2 == 0
                ]
            assert content == baseline, f"Probe series changed on {ranks} ranks"

    every_two = args.run_root / "series_interval2.csv"
    check_history(
        package,
        probes,
        4,
        [(0, step, float(step)) for step in range(1, 5) for _ in range(3)],
        "",
        every_two,
    )
    assert [int(row["level_step"]) for row in read_csv(every_two)] == [2, 2, 2, 4, 4, 4]

    expected = [
        (0, 1, 1.0),
        (1, 2, 1.0),
        (0, 2, 2.0),
        (1, 4, 2.0),
    ]
    every_two_coarse_steps = args.run_root / "refined_interval2.csv"
    check_history(
        refined_package, refined_probes, 2, expected, "refined_", every_two_coarse_steps
    )
    assert [
        (int(row["level"]), int(row["level_step"]), float(row["time"]))
        for row in read_csv(every_two_coarse_steps)
    ] == [(0, 2, 2.0), (1, 4, 2.0)]

    # Eight independent cell samples span all blocks at x=8 and wrap at x=0.
    # Both modes intentionally use the same CSV, including the two targets.
    points = args.run_root / "mixed_points.csv"
    targets = [(7.75, 8.0, 8.25), (0.25, 8.0, 8.25)]
    centers = list(itertools.product((7.5, 8.5, 15.5, 0.5), (7.5, 8.5), (7.5, 8.5)))
    points.write_text(
        "x,y,z\n" + "".join(f"{x},{y},{z}\n" for x, y, z in targets + centers)
    )
    baseline = None
    for ranks in sizes:
        cell = args.run_root / f"cell_r{ranks}.csv"
        subset = args.run_root / f"subset_r{ranks}.csv"
        linear = args.run_root / f"linear_r{ranks}.csv"
        reordered = args.run_root / f"reordered_r{ranks}.csv"
        final = args.run_root / f"linear_final_r{ranks}.csv"
        command = history(package, points, cell, 2, final=final)
        # Three adjacent linear outputs share the widest frame, even
        # when the first output requests only a subset of its columns.
        command[command.index("lbm3d.probe_groups=history")] += (
            " subset interpolated reordered"
        )
        command.extend(
            [
                "lbm3d.probe.history.interpolation=cell",
                f"lbm3d.probe.subset.input={points}",
                f"lbm3d.probe.subset.output={subset}",
                "lbm3d.probe.subset.fields=uy rho",
                f"lbm3d.probe.interpolated.input={points}",
                f"lbm3d.probe.interpolated.output={linear}",
                "lbm3d.probe.interpolated.fields=uz rho uy ux",
                f"lbm3d.probe.reordered.input={points}",
                f"lbm3d.probe.reordered.output={reordered}",
                "lbm3d.probe.reordered.fields=ux uy rho uz",
            ]
        )
        # Compare the default on one rank and four ranks against explicit
        # trilinear sampling on two, with separate cell-mode references.
        if ranks == 2:
            command.extend(
                [
                    "lbm3d.sample_points_interpolation=linear",
                    "lbm3d.probe.interpolated.interpolation=linear",
                ]
            )
        solve(command, f"linear_r{ranks}.log", ranks)
        raw, values, last = map(read_csv, (cell, linear, final))
        fields = ["uz", "rho", "uy", "ux"]
        assert list(values[0])[-4:] == fields
        for path, columns in ((subset, ["uy", "rho"]), (reordered, fields[::-1])):
            rows = read_csv(path)
            assert list(rows[0]) == list(values[0])[:-4] + columns
            for row, value in zip(rows, values, strict=True):
                assert row == {key: value[key] for key in row}
        count = len(targets) + len(centers)
        assert len(raw) == len(values) == 2 * count and len(last) == count
        for start in (0, count):
            for i, wx in enumerate(((0.75, 0.25), (0.25, 0.75))):
                first = start + len(targets) + 8 * i
                weights = list(itertools.product(wx, (0.5, 0.5), (0.25, 0.75)))
                for field in fields:
                    reference = sum(
                        a * b * c * float(row[field])
                        for (a, b, c), row in zip(
                            weights, raw[first : first + 8], strict=True
                        )
                    )
                    actual = float(values[start + i][field])
                    assert abs(actual - reference) < 2e-15, (
                        ranks,
                        start,
                        i,
                        field,
                        actual,
                        reference,
                    )
        for row, result in zip(values[-count:], last, strict=True):
            for field in fields:
                assert row[field] == result[field]
        content = linear.read_bytes(), final.read_bytes()
        if baseline is None:
            baseline = content
        assert content == baseline

    edge = args.run_root / "level_edge.csv"
    edge.write_text("x,y,z\n4.0,8.25,8.25\n")
    rejected_edge = subprocess.run(
        [
            *history(refined_package, edge, args.run_root / "level_edge_out.csv", 1),
            "lbm3d.probe.history.interpolation=linear",
        ],
        env=serial,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        check=False,
    )
    assert (
        rejected_edge.returncode and "same-level fluid support" in rejected_edge.stdout
    )

    fine_only_probes = args.run_root / "fine_only_probes.csv"
    fine_only_probes.write_text("x,y,z\n8.25,8.25,8.25\n")
    for interval, expected_steps in ((1, [1, 2]), (2, [2])):
        series = args.run_root / f"fine_only_interval{interval}.csv"
        solve(
            history(refined_package, fine_only_probes, series, 2, interval=interval),
            f"fine_only_interval{interval}.log",
            1,
        )
        rows = read_csv(series)
        assert [int(row["coarse_step"]) for row in rows] == expected_steps
        assert [int(row["level_step"]) for row in rows] == [
            2 * step for step in expected_steps
        ]
        assert [float(row["time"]) for row in rows] == expected_steps

    reference_rows = {
        (int(row["coarse_step"]), int(row["point"])): row
        for row in read_csv(args.run_root / "refined_series_r1.csv")
    }
    group_baselines = {}
    for ranks in sizes:
        outputs = {
            name: args.run_root / f"group_{name}_r{ranks}.csv"
            for name in ("density", "velocity", "fine")
        }
        command = [
            str(solver),
            f"package.path={refined_package}",
            "physics.nu=0.06",
            "max_step=4",
            "amrex.the_arena_init_size=0",
            "lbm3d.probe_groups=density velocity fine",
            f"lbm3d.probe.density.input={refined_probes}",
            f"lbm3d.probe.density.output={outputs['density']}",
            "lbm3d.probe.density.fields=rho",
            "lbm3d.probe.density.interval_steps=1",
            f"lbm3d.probe.velocity.input={refined_probes}",
            f"lbm3d.probe.velocity.output={outputs['velocity']}",
            "lbm3d.probe.velocity.fields=uz ux",
            "lbm3d.probe.velocity.interval_steps=2",
            f"lbm3d.probe.fine.input={fine_only_probes}",
            f"lbm3d.probe.fine.output={outputs['fine']}",
            "lbm3d.probe.fine.fields=uy",
            "lbm3d.probe.fine.interval_steps=1",
        ]
        solve(command, f"groups_r{ranks}.log", ranks)
        density = read_csv(outputs["density"])
        velocity = read_csv(outputs["velocity"])
        fine = read_csv(outputs["fine"])
        assert len(density) == 8 and len(velocity) == 4 and len(fine) == 4
        assert list(density[0])[-1:] == ["rho"]
        assert list(velocity[0])[-2:] == ["uz", "ux"]
        assert list(fine[0])[-1:] == ["uy"]
        for row in density:
            step = int(row["coarse_step"])
            point = int(row["point"])
            if step <= 2:
                assert row["rho"] == reference_rows[step, point]["rho"]
            assert float(row["time"]) == step
            assert int(row["level_step"]) == step * (1 << int(row["level"]))
        for row in velocity:
            step = int(row["coarse_step"])
            point = int(row["point"])
            assert step in (2, 4)
            if step <= 2:
                assert row["uz"] == reference_rows[step, point]["uz"]
                assert row["ux"] == reference_rows[step, point]["ux"]
        for row in fine:
            step = int(row["coarse_step"])
            assert step in (1, 2, 3, 4)
            assert int(row["level_step"]) == 2 * step
            if step <= 2:
                assert row["uy"] == reference_rows[step, 1]["uy"]
        for name, output in outputs.items():
            content = output.read_bytes()
            if name in group_baselines:
                assert content == group_baselines[name]
            else:
                group_baselines[name] = content
    for steps, expected_steps in ((0, []), (3, [2])):
        series = args.run_root / f"group_stop_{steps}.csv"
        run(
            [
                str(solver),
                f"package.path={refined_package}",
                "physics.nu=0.06",
                f"max_step={steps}",
                "lbm3d.probe_groups=density",
                f"lbm3d.probe.density.input={fine_only_probes}",
                f"lbm3d.probe.density.output={series}",
                "lbm3d.probe.density.fields=rho",
                "lbm3d.probe.density.interval_steps=2",
                "amrex.the_arena_init_size=0",
            ],
            args.run_root / f"group_stop_{steps}.log",
            serial,
        )
        assert [int(row["coarse_step"]) for row in read_csv(series)] == expected_steps

    buffered_series = args.run_root / "refined_buffered.csv"
    solve(
        history(refined_package, refined_probes, buffered_series, 65),
        "refined_buffered.log",
        1,
    )
    assert [
        (int(row["coarse_step"]), int(row["point"]))
        for row in read_csv(buffered_series)
    ] == [(step, point) for step in range(1, 66) for point in range(2)]

    rejected = subprocess.run(
        [
            str(solver),
            f"package.path={refined_package}",
            "physics.nu=0.06",
            "max_step=2",
            "lbm3d.probe_groups=history",
            "lbm3d.probe.history.fields=rho ux uy uz",
            f"lbm3d.probe.history.input={refined_probes}",
            f"lbm3d.probe.history.output={args.run_root / 'rejected.csv'}",
            "lbm3d.probe.history.interval_steps=0",
            "amrex.the_arena_init_size=0",
        ],
        env=serial,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        check=False,
    )
    assert rejected.returncode != 0
    assert "interval_steps>=1" in rejected.stdout
    overlapping = subprocess.run(
        [
            str(solver),
            f"package.path={package}",
            "physics.nu=0.06",
            "max_step=1",
            "lbm3d.probe_groups=history",
            "lbm3d.probe.history.fields=rho ux uy uz",
            f"lbm3d.probe.history.input={probes}",
            f"lbm3d.probe.history.output={args.run_root / 'overlap.csv'}",
            f"lbm3d.sample_points_input={probes}",
            f"lbm3d.sample_points_output={args.run_root / 'overlap.csv'}",
            "amrex.the_arena_init_size=0",
        ],
        env=serial,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        check=False,
    )
    assert overlapping.returncode != 0
    assert "Diagnostic outputs overlap" in overlapping.stdout
    for name, output_options in (
        (
            "duplicate_planes",
            [
                f"lbm3d.sample_plane_path={args.run_root / 'same_plane'}",
                f"lbm3d.sample_plane2_path={args.run_root / 'same_plane'}",
            ],
        ),
        (
            "plane_overwrites_points",
            [
                f"lbm3d.sample_plane_path={args.run_root / 'same_output'}",
                f"lbm3d.sample_points_input={probes}",
                f"lbm3d.sample_points_output={args.run_root / 'same_output.xdmf'}",
            ],
        ),
        (
            "points_overwrite_input",
            [
                f"lbm3d.sample_points_input={probes}",
                f"lbm3d.sample_points_output={probes}",
            ],
        ),
    ):
        result = subprocess.run(
            [
                str(solver),
                f"package.path={package}",
                "physics.nu=0.06",
                "max_step=1",
                "amrex.the_arena_init_size=0",
                *output_options,
            ],
            env=serial,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            check=False,
        )
        assert result.returncode != 0, name
        assert "Diagnostic output" in result.stdout, name
    empty_probes = args.run_root / "empty_probes.csv"
    empty_probes.write_text("x,y,z\n")
    rejected_empty = subprocess.run(
        [
            str(solver),
            f"package.path={package}",
            "physics.nu=0.06",
            "max_step=1",
            "lbm3d.probe_groups=history",
            "lbm3d.probe.history.fields=rho ux uy uz",
            f"lbm3d.probe.history.input={empty_probes}",
            f"lbm3d.probe.history.output={args.run_root / 'empty.csv'}",
            "amrex.the_arena_init_size=0",
        ],
        env=serial,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        check=False,
    )
    assert rejected_empty.returncode != 0
    assert "Sample point CSV has no coordinates" in rejected_empty.stdout
    group_base = [
        str(solver),
        f"package.path={package}",
        "physics.nu=0.06",
        "max_step=1",
        f"lbm3d.probe.a.input={probes}",
        f"lbm3d.probe.a.output={args.run_root / 'negative_group.csv'}",
        "lbm3d.probe.a.fields=rho",
        "lbm3d.probe.a.interval_steps=1",
        "amrex.the_arena_init_size=0",
    ]
    for name, settings, expected_error in (
        (
            "duplicate_name",
            ["lbm3d.probe_groups=a a"],
            "Duplicate probe group name",
        ),
        (
            "duplicate_field",
            ["lbm3d.probe_groups=a", "lbm3d.probe.a.fields=rho rho"],
            "unknown or duplicate field",
        ),
        (
            "pressure_field",
            ["lbm3d.probe_groups=a", "lbm3d.probe.a.fields=pressure"],
            "unknown or duplicate field",
        ),
        (
            "bad_interval",
            ["lbm3d.probe_groups=a", "lbm3d.probe.a.interval_steps=0"],
            "interval_steps>=1",
        ),
        (
            "output_alias",
            ["lbm3d.probe_groups=a", f"lbm3d.probe.a.output={probes}"],
            "Diagnostic output",
        ),
        (
            "removed_entry",
            [
                f"lbm3d.probe_series_input={probes}",
                f"lbm3d.probe_series_output={args.run_root / 'removed_entry.csv'}",
            ],
            "lbm3d.probe_series_* was removed",
        ),
    ):
        result = subprocess.run(
            [*group_base, *settings],
            env=serial,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            check=False,
        )
        assert result.returncode != 0, name
        assert expected_error in result.stdout, name
    print(
        "PROBE_SERIES_PASS ranks="
        + ",".join(map(str, sizes))
        + " single_steps=4 refined_steps=2"
    )


if __name__ == "__main__":
    main()
