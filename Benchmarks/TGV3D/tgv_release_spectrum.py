"""V2 installed build: dense scalar audit and comparison of temporary FFT samples."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import tempfile

if __package__:
    from . import (
        tgv_fourier as fourier,
        tgv_peak_phase as phase,
        tgv_release as release,
        tgv_spectrum as spectrum,
    )
else:
    import tgv_fourier as fourier
    import tgv_peak_phase as phase
    import tgv_release as release
    import tgv_spectrum as spectrum

dns = release.dns
DATA = release.DATA
MODELS = ("laminar", "smagorinsky")


def expected_inputs(n):
    check = json.loads((DATA / "candidate_20261216/check.json").read_text())["grids"][
        str(n)
    ]
    return {
        "pre.inputs": check["pre_input_sha256"],
        **{model + ".inputs": check["runs"][model]["input_sha256"] for model in MODELS},
    }


def generate(install, source, out, n, scratch, parallel):
    """Reuse the release replay inputs, enabling every-step metrics and series."""
    # Don't launch a new pair if any scalar-run setting has changed.
    for filename, digest in expected_inputs(n).items():
        if dns.sha256(source / filename) != digest:
            raise ValueError(f"Unexpected release input: {filename}")
    out.mkdir(parents=True)
    stride = round(n / (2 * math.pi * dns.U0))
    last = math.ceil(dns.TARGET_TIME * n / (2 * math.pi * dns.U0))
    with tempfile.TemporaryDirectory(dir=scratch) as tmp:
        work = Path(tmp)

        def execute(name, inputs, log, gpu):
            shutil.copy(out / inputs, work)
            env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu), OMP_NUM_THREADS="2")
            with (out / log).open("x") as stream:
                subprocess.run(
                    [install / "bin" / name, "--config", inputs],
                    cwd=work,
                    env=env,
                    stdin=subprocess.DEVNULL,
                    stdout=stream,
                    stderr=subprocess.STDOUT,
                    check=True,
                )

        shutil.copy(source / "pre.inputs", out)
        execute("exaflow_preprocess", "pre.inputs", "pre.log", 0)

        def solve(gpu, model):
            filename = f"{model}.inputs"
            text = (source / filename).read_text()
            key = f"log.metrics_interval_steps = {n * 25 // 128}"
            if text.splitlines().count(key) != 1:
                raise ValueError("Expected the unmodified release cadence")
            (out / filename).write_text(
                text.replace(key, "log.metrics_interval_steps = 1")
                + f"volume.output_file = {model}.h5\nseries.interval_steps = {stride}\n"
            )
            execute("exaflow", filename, f"{model}.dense.log", gpu)

        if parallel:
            with ThreadPoolExecutor(max_workers=2) as pool:
                list(pool.map(solve, (0, 1), MODELS))
        else:
            for model in MODELS:
                solve(0, model)
        # Serialize FFT work to keep at most one assembled field resident.
        for model in MODELS:
            dense = out / f"{model}.dense.log"
            volume = work / f"{model}.h5"
            spectrum.select_samples(dense, out / f"{model}.log", n)
            with dense.open() as stream:
                mach = spectrum.mach_summary(stream, last, 1)
            data = dict(
                spectra=spectrum.series(volume, n, last),
                mach=mach,
                temporary_bytes=volume.stat().st_size,
            )
            (out / f"{model}.json").write_text(json.dumps(data, allow_nan=False) + "\n")
            volume.unlink()


def phase_range(rows, stride, verdict):
    # Offset trials use the same differentiation width. Keep the original
    # T07 first/last treatment only for its official assessment.
    trials = phase.peaks(
        [r["time"] * dns.U0 for r in rows],
        [r["mean_kinetic"] / dns.U0**2 for r in rows],
        stride,
        stride,
    )
    if trials[0]["time"] != verdict["dissipation_peak_time"]:
        raise ValueError("Offset zero disagrees with the T07 peak")
    shifts = [abs(t["time"] - verdict["dns_dissipation_peak_time"]) for t in trials]
    return dict(
        phases=stride,
        minimum=min(shifts),
        maximum=max(shifts),
        outside=sum(x > dns.LIMITS["dissipation_peak_time_error"] for x in shifts),
    )


def verify_clock(dense, sparse, grid, verdict):
    rows = dns.parse_log(dense, grid)
    last = math.ceil(dns.TARGET_TIME * grid / (2 * math.pi * dns.U0))
    with dense.open() as stream:
        mach = spectrum.mach_summary(stream, last, 1)
    # Require the sparse file to be a literal selection of this same run,
    # including build and model identity, every-step peaks and finalization.
    with tempfile.TemporaryDirectory() as tmp:
        selected_path = Path(tmp) / "selected.log"
        spectrum.select_samples(dense, selected_path, grid)
        if dns.sha256(selected_path) != dns.sha256(sparse):
            raise ValueError("Sparse file is not from this run")
    if any(
        not math.isclose(r["time"], r["step"] * 2 * math.pi / grid, rel_tol=1e-12)
        for r in rows
    ):
        raise ValueError("Wrong dense physical clock")
    return dict(
        mach=mach,
        phase_error=phase_range(rows, grid * 25 // 128, verdict),
        minimum_population=min(r["min_f"] for r in rows),
        minimum_density=min(r["min_rho"] for r in rows),
        mass_drift=max(abs(r["mean_rho"] - 1) for r in rows),
        dense_sha256=dns.sha256(dense),
    )


def shell_checks(frames, old, ref, n):
    if set(frames) != {"0", "5", "9", "10"} or frames != old:
        raise ValueError("Different FFT times, means or shell energies")
    maximum = n // 2 - 1
    if maximum > (ref["n"] - 1) // 3:
        raise ValueError("Incomplete Fourier reference band")
    result = {}
    for time in fourier.TARGETS:
        x = frames[str(time)]["shells"]
        y = ref["shells"][time]
        error = fourier.relative(x, y, maximum)
        result[str(time)] = dict(
            last_shell=maximum,
            l1=error,
            l1_through_63=fourier.relative(x, y, 63),
            below_suggested_limit=error <= 0.15,
        )
    return result


def verify(out, original, n, table, solver, preprocess, ref):
    # The only permitted differences relative to the scalar replay are
    # every-step metrics and the two temporary series directives.
    expected = expected_inputs(n)
    if dns.sha256(out / "pre.inputs") != expected["pre.inputs"]:
        raise ValueError("Preprocessing changed")
    stride = round(n / (2 * math.pi * dns.U0))
    for model in MODELS:
        name = model + ".inputs"
        text = (out / name).read_text()
        suffix = f"volume.output_file = {model}.h5\nseries.interval_steps = {stride}\n"
        base = text.removesuffix(suffix).replace(
            "log.metrics_interval_steps = 1\n",
            f"log.metrics_interval_steps = {n * 25 // 128}\n",
        )
        if (
            not text.endswith(suffix)
            or sha256(base.encode()).hexdigest() != expected[name]
        ):
            raise ValueError("Unexpected spectrum settings")
    result = release.assess(out, original, n, table, solver, preprocess)
    archive = "v2_midpoint_20261216" if n == 192 else "v2_20261216"
    previous = json.loads((DATA / archive / f"tgv{n}.json").read_text())
    fourier.archive.validate(previous, n)
    for model, row in result["runs"].items():
        path = out / f"{model}.json"
        values = json.loads(path.read_text())
        frames = values["spectra"]
        row.update(
            verify_clock(
                out / f"{model}.dense.log", out / f"{model}.log", n, row["scalars"]
            )
        )
        if row["mach"] != values["mach"]:
            raise ValueError("Incorrect dense Mach summary")
        row.update(
            spectrum_sha256=dns.sha256(path),
            temporary_bytes=values["temporary_bytes"],
            max_parseval=max(f["parseval"] for f in frames.values()),
            errors=shell_checks(frames, previous["runs"][model]["spectra"], ref, n),
        )
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("candidate", "original", "install", "dns_table"):
        parser.add_argument(key, type=Path)
    parser.add_argument("--grid", type=int, action="append", choices=(128, 192, 256))
    parser.add_argument(
        "--generate-from",
        type=Path,
        help="Original public-input replay folder. Omit for offline verification.",
    )
    parser.add_argument("--scratch", type=Path)
    parser.add_argument(
        "--two-gpu", action="store_true", help="Run the pair on local GPUs 0 and 1"
    )
    args = parser.parse_args()
    table = dns.dns_table(args.dns_table)
    install = args.install.resolve()
    solver = dns.sha256(install / "bin/exaflow")
    pre = dns.sha256(install / "bin/exaflow_preprocess")
    base = DATA / "v2_fourier_20261216"
    ref = fourier.parse(base / "n512f200.txt", 512, 200)
    check = json.loads((base / "comparison.json").read_text())
    if (
        not check["reference_screen"]
        or ref["sha256"] != check["runs"]["n512f200"]["sha256"]
        or check["table_sha256"] != dns.DNS_SHA256
    ):
        raise ValueError("Unverified Fourier reference")
    results = {}
    for n in args.grid or (128, 192, 256):
        folder = args.candidate / str(n)
        if args.generate_from:
            generate(
                install,
                args.generate_from / str(n),
                folder,
                n,
                args.scratch,
                args.two_gpu,
            )
        results[n] = verify(
            folder, args.original / f"v2_{n}", n, table, solver, pre, ref
        )
    print(
        json.dumps(
            dict(
                solver=solver,
                preprocess=pre,
                reference=ref["sha256"],
                dns=dns.DNS_SHA256,
                grids=results,
            ),
            indent=2,
            allow_nan=False,
        )
    )


if __name__ == "__main__":
    main()
