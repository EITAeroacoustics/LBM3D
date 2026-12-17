"""Check fixed probe series cadence, AA parity, and MPI ownership."""

from __future__ import annotations

import argparse
import csv
import os
import subprocess
from pathlib import Path


HERE = Path(__file__).resolve().parent
RANK_WRAPPER = HERE.parents[1] / "Benchmarks" / "TGV3D" / "rank_gpu.py"


def run(command: list[str], log: Path, env: dict[str, str]) -> None:
    with log.open("w") as stream:
        subprocess.run(
            command, env=env, stdout=stream, stderr=subprocess.STDOUT, check=True
        )


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("preprocess", type=Path)
    parser.add_argument("solver", type=Path)
    parser.add_argument("run_root", type=Path)
    parser.add_argument("--mpirun", default="mpirun")
    args = parser.parse_args()
    preprocess = args.preprocess.resolve(strict=True)
    solver = args.solver.resolve(strict=True)
    args.run_root.mkdir(parents=True, exist_ok=False)
    package = args.run_root / "package"
    probes = args.run_root / "probes.csv"
    probes.write_text("x,y,z\n0.5,0.5,0.5\n7.5,8.5,2.5\n15.5,8.5,8.5\n")
    preprocess_env = os.environ.copy()
    preprocess_env.pop("CUDA_VISIBLE_DEVICES", None)
    preprocess_env.pop("DISPLAY", None)
    preprocess_env["OMP_NUM_THREADS"] = "1"
    run(
        [
            str(preprocess),
            "case.kind=tgv",
            f"package.path={package}",
            "geometry.prob_lo=0 0 0",
            "geometry.prob_hi=16 16 16",
            "geometry.is_periodic=1 1 1",
            "amr.n_cell=16 16 16",
            "amr.max_level=0",
            "amr.max_grid_size=8",
            "amr.blocking_factor=8",
            "tgv.U0=0.02",
        ],
        args.run_root / "preprocess.log",
        preprocess_env,
    )

    baseline = None
    for ranks in (1, 2, 4):
        series = args.run_root / f"series_r{ranks}.csv"
        final = args.run_root / f"final_r{ranks}.csv"
        command = [
            str(solver),
            f"package.path={package}",
            "physics.nu=0.06",
            "max_step=4",
            "amrex.the_arena_init_size=0",
            "lbm3d.probe_groups=history",
            "lbm3d.probe.history.fields=rho ux uy uz",
            f"lbm3d.probe.history.input={probes}",
            f"lbm3d.probe.history.output={series}",
            f"lbm3d.sample_points_input={probes}",
            f"lbm3d.sample_points_output={final}",
        ]
        env = os.environ.copy()
        env.pop("DISPLAY", None)
        if ranks == 1:
            env["CUDA_VISIBLE_DEVICES"] = "0"
        else:
            env["LBM_GPU_MAP"] = ",".join(map(str, range(ranks)))
            command = [
                args.mpirun,
                "-np",
                str(ranks),
                "python3",
                str(RANK_WRAPPER),
                *command,
            ]
        run(command, args.run_root / f"solver_r{ranks}.log", env)
        assert not Path(f"{series}.partial").exists()
        rows = read_csv(series)
        assert len(rows) == 12
        assert [(int(row["level_step"]), int(row["point"])) for row in rows] == [
            (step, point) for step in range(1, 5) for point in range(3)
        ]
        assert all(float(row["time"]) == int(row["level_step"]) for row in rows)
        assert all(int(row["level"]) == 0 for row in rows)
        final_rows = read_csv(final)
        for point, last in enumerate(rows[-3:]):
            for field in ("rho", "ux", "uy", "uz"):
                assert last[field] == final_rows[point][field]
        content = series.read_bytes()
        if baseline is None:
            baseline = content
        else:
            assert content == baseline, f"Probe series changed on {ranks} ranks"

    every_two = args.run_root / "series_interval2.csv"
    run(
        [
            str(solver),
            f"package.path={package}",
            "physics.nu=0.06",
            "max_step=4",
            "lbm3d.probe_groups=history",
            "lbm3d.probe.history.fields=rho ux uy uz",
            f"lbm3d.probe.history.input={probes}",
            f"lbm3d.probe.history.output={every_two}",
            "lbm3d.probe.history.interval_steps=2",
            "amrex.the_arena_init_size=0",
        ],
        args.run_root / "interval2.log",
        {**os.environ, "CUDA_VISIBLE_DEVICES": "0"},
    )
    assert [int(row["level_step"]) for row in read_csv(every_two)] == [2, 2, 2, 4, 4, 4]

    refined_package = args.run_root / "refined_package"
    refined_probes = args.run_root / "refined_probes.csv"
    refined_probes.write_text("x,y,z\n0.5,0.5,0.5\n8.25,8.25,8.25\n")
    run(
        [
            str(preprocess),
            "case.kind=tgv",
            f"package.path={refined_package}",
            "geometry.prob_lo=0 0 0",
            "geometry.prob_hi=16 16 16",
            "geometry.is_periodic=1 1 1",
            "amr.n_cell=16 16 16",
            "amr.max_level=0",
            "amr.max_grid_size=8",
            "amr.blocking_factor=8",
            "refinement.n_levels=2",
            "refinement.level1.parent_boxes=4 4 4 11 11 11",
            "tgv.U0=0.02",
        ],
        args.run_root / "preprocess_refined.log",
        preprocess_env,
    )
    refined_baseline = None
    expected = [
        (0, 1, 1.0),
        (1, 2, 1.0),
        (0, 2, 2.0),
        (1, 4, 2.0),
    ]
    for ranks in (1, 2, 4):
        series = args.run_root / f"refined_series_r{ranks}.csv"
        final = args.run_root / f"refined_final_r{ranks}.csv"
        command = [
            str(solver),
            f"package.path={refined_package}",
            "physics.nu=0.06",
            "max_step=2",
            "amrex.the_arena_init_size=0",
            "lbm3d.probe_groups=history",
            "lbm3d.probe.history.fields=rho ux uy uz",
            f"lbm3d.probe.history.input={refined_probes}",
            f"lbm3d.probe.history.output={series}",
            f"lbm3d.sample_points_input={refined_probes}",
            f"lbm3d.sample_points_output={final}",
        ]
        env = os.environ.copy()
        env.pop("DISPLAY", None)
        if ranks == 1:
            env["CUDA_VISIBLE_DEVICES"] = "0"
        else:
            env["LBM_GPU_MAP"] = ",".join(map(str, range(ranks)))
            command = [
                args.mpirun,
                "-np",
                str(ranks),
                "python3",
                str(RANK_WRAPPER),
                *command,
            ]
        run(command, args.run_root / f"refined_r{ranks}.log", env)
        rows = read_csv(series)
        assert [
            (int(row["level"]), int(row["level_step"]), float(row["time"]))
            for row in rows
        ] == expected
        assert [int(row["coarse_step"]) for row in rows] == [1, 1, 2, 2]
        assert [int(row["point"]) for row in rows] == [0, 1, 0, 1]
        final_rows = read_csv(final)
        for point, last in enumerate(rows[-2:]):
            final_row = final_rows[point]
            for field in ("rho", "ux", "uy", "uz"):
                assert last[field] == final_row[field]
        content = series.read_bytes()
        if refined_baseline is None:
            refined_baseline = content
        else:
            assert content == refined_baseline

    every_two_coarse_steps = args.run_root / "refined_interval2.csv"
    run(
        [
            str(solver),
            f"package.path={refined_package}",
            "physics.nu=0.06",
            "max_step=2",
            "lbm3d.probe_groups=history",
            "lbm3d.probe.history.fields=rho ux uy uz",
            f"lbm3d.probe.history.input={refined_probes}",
            f"lbm3d.probe.history.output={every_two_coarse_steps}",
            "lbm3d.probe.history.interval_steps=2",
            "amrex.the_arena_init_size=0",
        ],
        args.run_root / "refined_interval2.log",
        {**os.environ, "CUDA_VISIBLE_DEVICES": "0"},
    )
    assert [
        (int(row["level"]), int(row["level_step"]), float(row["time"]))
        for row in read_csv(every_two_coarse_steps)
    ] == [(0, 2, 2.0), (1, 4, 2.0)]

    fine_only_probes = args.run_root / "fine_only_probes.csv"
    fine_only_probes.write_text("x,y,z\n8.25,8.25,8.25\n")
    for interval, expected_steps in ((1, [1, 2]), (2, [2])):
        series = args.run_root / f"fine_only_interval{interval}.csv"
        run(
            [
                str(solver),
                f"package.path={refined_package}",
                "physics.nu=0.06",
                "max_step=2",
                "lbm3d.probe_groups=history",
                "lbm3d.probe.history.fields=rho ux uy uz",
                f"lbm3d.probe.history.input={fine_only_probes}",
                f"lbm3d.probe.history.output={series}",
                f"lbm3d.probe.history.interval_steps={interval}",
                "amrex.the_arena_init_size=0",
            ],
            args.run_root / f"fine_only_interval{interval}.log",
            {**os.environ, "CUDA_VISIBLE_DEVICES": "0"},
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
    for ranks in (1, 2, 4):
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
        env = os.environ.copy()
        env.pop("DISPLAY", None)
        if ranks == 1:
            env["CUDA_VISIBLE_DEVICES"] = "0"
        else:
            env["LBM_GPU_MAP"] = ",".join(map(str, range(ranks)))
            command = [
                args.mpirun,
                "-np",
                str(ranks),
                "python3",
                str(RANK_WRAPPER),
                *command,
            ]
        run(command, args.run_root / f"groups_r{ranks}.log", env)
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
            {**os.environ, "CUDA_VISIBLE_DEVICES": "0"},
        )
        assert [int(row["coarse_step"]) for row in read_csv(series)] == expected_steps

    buffered_series = args.run_root / "refined_buffered.csv"
    run(
        [
            str(solver),
            f"package.path={refined_package}",
            "physics.nu=0.06",
            "max_step=65",
            "lbm3d.probe_groups=history",
            "lbm3d.probe.history.fields=rho ux uy uz",
            f"lbm3d.probe.history.input={refined_probes}",
            f"lbm3d.probe.history.output={buffered_series}",
            "amrex.the_arena_init_size=0",
        ],
        args.run_root / "refined_buffered.log",
        {**os.environ, "CUDA_VISIBLE_DEVICES": "0"},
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
        env={**os.environ, "CUDA_VISIBLE_DEVICES": "0"},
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
        env={**os.environ, "CUDA_VISIBLE_DEVICES": "0"},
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
                f"lbm3d.sample_plane_path={args.run_root / 'same_plane.xdmf'}",
                f"lbm3d.sample_plane2_path={args.run_root / 'same_plane.xdmf'}",
            ],
        ),
        (
            "plane_overwrites_points",
            [
                f"lbm3d.sample_plane_path={args.run_root / 'same_output.xdmf'}",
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
            env={**os.environ, "CUDA_VISIBLE_DEVICES": "0"},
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
        env={**os.environ, "CUDA_VISIBLE_DEVICES": "0"},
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
            env={**os.environ, "CUDA_VISIBLE_DEVICES": "0"},
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            check=False,
        )
        assert result.returncode != 0, name
        assert expected_error in result.stdout, name
    print("PROBE_SERIES_PASS ranks=1,2,4 single_steps=4 refined_steps=2")


if __name__ == "__main__":
    main()
