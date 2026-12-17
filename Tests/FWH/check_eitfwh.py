"""Run the F6 manufactured monopole through actual V1 output and EITFWH."""

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

import h5py
import numpy as np
from check_acceptance import geometry
from check_geometry import check


def run(folder, *cmd, error=None):
    proc = subprocess.run(
        list(map(str, cmd)),
        cwd=folder,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        timeout=180,
        env=dict(os.environ, OMP_NUM_THREADS="2", OPENBLAS_NUM_THREADS="1"),
    )
    check(
        (
            proc.returncode == 0
            if error is None
            else proc.returncode != 0 and error in proc.stdout
        ),
        proc.stdout[-1500:],
    )


def compare(folder):
    metrics = {}
    with (
        h5py.File(folder / "analytic.h5") as h,
        h5py.File(folder / "short_batch.h5") as other,
    ):
        check(
            h.attrs["complete"] == 1
            and h.attrs["source_frames"] == 160
            and set(h) == {"cube", "cube_half", "ball", "ball_half"},
            "result metadata",
        )
        for name in h:
            check(set(h[name]) == {"0", "1"}, name)
            for index in h[name]:
                key = f"{name}/{index}"
                group = h[key]
                t = group["time"][:]
                total = group["p_total"][:]
                check(
                    len(t) == 141
                    and np.allclose(np.diff(t), 1.0)
                    and np.array_equal(
                        total, group["p_loading"][:] + group["p_thickness"][:]
                    ),
                    key,
                )
                for field in group:
                    check(
                        np.array_equal(group[field][:], other[key][field][:]),
                        (key, field),
                    )
                distance = np.linalg.norm(group.attrs["position"] - 16)
                phase = 2 * np.pi / 16 * (distance - t / np.sqrt(3))
                reference = np.column_stack((np.cos(phase), np.sin(phase)))
                scaled = total * distance / 1.0e-5
                real, imag = np.linalg.lstsq(reference, scaled, rcond=None)[0]
                gain = np.hypot(real, imag)
                degrees = np.degrees(np.arctan2(-imag, real))
                residual = np.sqrt(np.mean((scaled - reference[:, 0]) ** 2))
                check(
                    abs(gain - 1) < 0.03 and abs(degrees) < 0.5 and residual < 0.025,
                    key,
                )
                metrics[key] = dict(
                    gain=gain, phase_deg=degrees, normalized_rms=residual, frames=len(t)
                )
    return metrics


def exercise(args, folder):
    config, groups = geometry()
    (folder / "pre").write_text(config.replace("unused", "package"))
    (folder / "groups").write_text(groups)
    launch = ["mpirun", "--bind-to", "none", "-np", 1]
    run(folder, *launch, args.preprocess, "--config", "pre")

    def generate(steps, mode):
        run(folder, *launch, args.solver, "package", "groups", steps, mode, 0)

    def post(source, *extra, error=None):
        run(
            folder,
            sys.executable,
            args.bridge,
            source,
            "--group",
            "wave",
            "--observer",
            64,
            16,
            16,
            "--observer",
            16,
            80,
            16,
            *extra,
            error=error,
        )

    generate(159, "analytic")
    post("analytic", "--check")
    post("analytic", "--output", "analytic.h5")
    post("analytic", "--batch", 1, "--output", "short_batch.h5")
    post("analytic", "--output", "analytic.h5", error="output exists")
    metrics = compare(folder)
    # Independent check with the original evolving AA plane wave and a
    # restart in the middle of the finite-difference history.
    generate(48, "wave")
    generate(48, "resume")
    for source in ("wave", "resume"):
        post(source, "--surfaces", "ball", "--output", source + ".h5")
    with (
        h5py.File(folder / "wave.h5") as full,
        h5py.File(folder / "resume.h5") as resumed,
    ):
        check(len(resumed.attrs["source_runs"].split()) == 2, "missing parent")
        for index in ("0", "1"):
            key = "ball/" + index
            for field in full[key]:
                check(
                    np.array_equal(full[key][field][:], resumed[key][field][:]), field
                )
    if args.post:
        from check_post import post_test

        generate(167, "harmonic")
        metrics["mpi_post"] = post_test(folder, args.post)
    part = folder / "analytic/wave/samples_000003.h5"
    part.rename(folder / "removed.h5")
    post("analytic", "--output", "broken.h5", error="samples_000003.h5")
    check(not (folder / "broken.h5").exists(), "published incomplete output")
    return metrics


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for item in ("preprocess", "solver", "bridge", "report"):
        parser.add_argument(item, type=lambda path: Path(path).resolve())
    parser.add_argument("--post", type=lambda path: Path(path).resolve())
    args = parser.parse_args()
    with TemporaryDirectory() as tmp:
        results = exercise(args, Path(tmp))
    args.report.write_text(json.dumps(results, indent=2) + "\n")
    print(
        "PASS",
        len(results) - int(bool(args.post)),
        "signals, batch invariance, restart and missing part",
    )
