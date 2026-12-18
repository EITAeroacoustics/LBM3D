"""V2: shell energy from temporary single-level, periodic TGV HDF5 series."""

import argparse
import json
import math
import os
from pathlib import Path
import subprocess
import tempfile
import time

import numpy as np

if __package__:
    from . import T07_dns_re1600 as dns
else:
    import T07_dns_re1600 as dns


def shell_energy(velocity):
    # Orthonormal wavenumber shells of unit width, centered on integers.
    n = velocity.shape[0]
    if velocity.shape != (n, n, n, 3) or n < 4 or not np.isfinite(velocity).all():
        raise ValueError("Expected finite cubic velocity")
    k = np.rint(np.fft.fftfreq(n) * n).astype(np.int32)
    squares = k * k
    half = n // 2 + 1
    radius = (
        squares[:, None, None] + squares[None, :, None] + squares[None, None, :half]
    )
    shell = np.floor(np.sqrt(radius) + 0.5).astype(np.int32)
    weights = np.full(half, 2.0)
    weights[0] = 1.0
    if n % 2 == 0:
        weights[-1] = 1.0
    physical = 0.0
    energy = np.zeros(int(shell.max()) + 1)
    mean = []
    for axis in range(3):
        u = velocity[..., axis]
        mean.append(float(u.mean()))
        field = u - mean[-1]
        physical += 0.5 * np.mean(field**2)
        transform = np.fft.rfftn(field, norm="forward")
        power = 0.5 * weights * abs(transform) ** 2
        energy += np.bincount(shell.ravel(), power.ravel())
        del transform, power
    err = float(abs(energy.sum() - physical) / max(physical, np.finfo(float).tiny))
    if not math.isfinite(err) or err > 1e-11:
        raise ValueError("Parseval mismatch")
    return dict(
        mean=mean, physical=float(physical), parseval=err, shells=energy.tolist()
    )


def read_velocity(frame, n):
    field = np.empty((n, n, n, 3))
    seen = np.zeros((n, n, n), bool)
    for region in frame.values():
        if int(region.attrs["level"]) != 0:
            raise ValueError("Expected one level")
        velocity = region["velocity"]
        start = [int(region.attrs[f"lower_{i}"]) for i in (2, 1, 0)]
        for axis, lo in zip((2, 1, 0), start):
            dx = float(region.attrs[f"spacing_{axis}"])
            origin = float(region.attrs[f"origin_{axis}"])
            if (
                not math.isclose(dx, 2 * np.pi / n, rel_tol=1e-12)
                or abs(origin - dx * lo) > 1e-12
            ):
                raise ValueError("Different TGV domain")
        if (
            len(velocity.shape) != 4
            or velocity.shape[-1] != 3
            or velocity.dtype != np.float64
        ):
            raise ValueError("Wrong velocity layout")
        if any(
            lo < 0 or lo + width > n for lo, width in zip(start, velocity.shape[:3])
        ):
            raise ValueError("Out-of-domain block")
        block = tuple(
            slice(lo, lo + width) for lo, width in zip(start, velocity.shape[:3])
        )
        if seen[block].any():
            raise ValueError("Overlapping regions")
        seen[block] = True
        field[block] = velocity[...]
    if not seen.all():
        raise ValueError("Missing region")
    return field


def series(path, n, last):
    import h5py

    with h5py.File(path, "r") as file:
        if int(file.attrs["layout_version"]) != 3:
            raise ValueError("Expected volume series")
        frames = {}
        for group in file.values():
            step = int(group.attrs["coarse_step"])
            t = float(group.attrs["time"]) * dns.U0
            if step in frames or abs(t - step * 2 * np.pi * dns.U0 / n) > 1e-10:
                raise ValueError("Unexpected step or time")
            frames[step] = (t, group)
        if min(frames) != 0 or max(frames) != last:
            raise ValueError("Missing initial or final sample")
        samples = {}
        for target in (0, 5, 9, 10):
            step = (
                min(frames, key=lambda s: abs(frames[s][0] - target))
                if target != 10
                else last
            )
            t, frame = frames[step]
            if abs(t - target) > 0.01:
                raise ValueError("Spectrum outside sampling window")
            field = read_velocity(frame, n)
            field /= dns.U0
            values = shell_energy(field)
            del field
            if target == 0 and abs(values["shells"][2] - 0.125) > 1e-7:
                raise ValueError("Initial TGV shell mismatch")
            samples[str(target)] = dict(step=step, t=t, **values)
        return samples


def select_samples(dense, logpath, grid):
    # Keep the established integer cadence for the verdict. Preserve the
    # original dense log for phase checks without rerunning either solver.
    rows = dns.parse_log(dense, grid)
    stride = grid * 25 // 128
    last = math.ceil(10 * grid / (2 * math.pi * dns.U0))
    if len(rows) != last or any(
        row["step"] != step
        or not math.isclose(row["time"], step * 2 * math.pi / grid, rel_tol=1.0e-12)
        for step, row in enumerate(rows, 1)
    ):
        raise ValueError("Expected all TGV steps")
    with dense.open() as source, logpath.open("x") as out:
        for line in source:
            if line.startswith("LBM_METRICS "):
                step = int(
                    dict(item.split("=", 1) for item in line.split()[1:])["step"]
                )
                if step not in (1, last) and step % stride:
                    continue
            out.write(line)
    expected = [
        row for row in rows if row["step"] in (1, last) or row["step"] % stride == 0
    ]
    if dns.parse_log(logpath, grid) != expected:
        raise ValueError("Changed metrics while selecting T07 samples")


def mach_summary(lines, final_step, interval):
    """Require the requested clock, distinguishing sampled and every-step peaks."""
    expected = sorted({1, final_step, *range(interval, final_step + 1, interval)})
    samples = []
    for line in lines:
        if not line.startswith("LBM_METRICS "):
            continue
        tokens = line.split()[1:]
        fields = dict(token.split("=", 1) for token in tokens)
        step = int(fields["step"])
        ma = float(fields.get("max_ma", "nan"))
        if len(tokens) != len(fields) or not 0 < ma < 0.3:
            raise ValueError(f"Invalid TGV Mach sample at step {step}: {ma}")
        samples.append((step, ma))
    if [step for step, _ in samples] != expected:
        raise ValueError("Incomplete TGV Mach clock")
    step, peak = max(samples, key=lambda sample: sample[1])
    return dict(samples=len(samples), interval=interval, peak_step=step, max_ma=peak)


def run(args):
    grid = args.grid
    reference = dns.dns_table(args.dns)
    source = dns.HERE / "inputs_dns_re1600_128"
    if dns.sha256(source) != dns.INPUT_SHA256[128]:
        raise ValueError("Changed TGV fixture")
    output = args.output.resolve()
    output.mkdir(parents=True)
    inputs = output / "inputs"
    inputs.write_text(
        source.read_text().replace("128 128 128", f"{grid} {grid} {grid}")
    )
    stride = round(grid / (2 * np.pi * dns.U0))
    metrics_interval = 1 if grid == 192 else grid * 25 // 128
    report = dict(
        solver=dns.sha256(args.solver),
        preprocess=dns.sha256(args.preprocess),
        grid=grid,
        reference=dns.DNS_SHA256,
        input=dns.sha256(inputs),
        cs=0.1,
        interval=stride,
        runs={},
    )
    with tempfile.TemporaryDirectory(dir=args.scratch) as tmp:
        package = Path(tmp) / "package"
        with (output / "pre.log").open("w") as log:
            subprocess.run(
                [args.preprocess, inputs, "case.kind=tgv", f"package.path={package}"],
                stdout=log,
                stderr=subprocess.STDOUT,
                check=True,
            )
        for model in ("laminar", "smagorinsky"):
            logpath = output / f"{model}.log"
            capture = output / f"{model}.dense.log" if grid == 192 else logpath
            volume = Path(tmp) / f"{model}.h5"
            cmd = [
                args.solver,
                f"package.path={package}",
                "physics.nu=0.000025",
                "max_step=100000",
                "stop_time=250",
                f"lbm3d.metrics_interval={metrics_interval}",
                "amrex.the_arena_init_size=0",
                f"turbulence.model={model}",
                f"lbm3d.volume_path={volume}",
                f"lbm3d.series_interval_steps={stride}",
            ]
            if model == "smagorinsky":
                cmd.append("turbulence.cs=0.1")
            start = time.monotonic()
            with capture.open("w") as log:
                subprocess.run(
                    cmd,
                    env=dict(os.environ, CUDA_VISIBLE_DEVICES=str(args.gpu)),
                    stdout=log,
                    stderr=subprocess.STDOUT,
                    check=True,
                )
            elapsed = time.monotonic() - start
            if capture != logpath:
                select_samples(capture, logpath, grid)
            if (
                model == "smagorinsky"
                and "TURBULENCE model=smagorinsky" not in logpath.read_text()
            ):
                raise ValueError("Missing SGS model")
            row = dns.assess(logpath, grid, reference)
            with capture.open() as lines:
                mach = mach_summary(lines, row["steps"], metrics_interval)
            data = series(volume, grid, row["steps"])
            report["runs"][model] = dict(
                scalars=row,
                mach=mach,
                spectra=data,
                seconds=elapsed,
                temporary_bytes=volume.stat().st_size,
            )
            volume.unlink()
            print(model, row["checks"], elapsed, flush=True)
    (output / "report.json").write_text(
        json.dumps(report, allow_nan=False, indent=2) + "\n"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("preprocess", "solver", "dns", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--gpu", type=int, required=True)
    parser.add_argument("--grid", type=int, choices=(128, 192, 256), default=128)
    parser.add_argument("--scratch", type=Path)
    run(parser.parse_args())
