"""E3 small-workstation decomposition and paired production runs."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from check_rebind import check, fixture, prepare_case
from measure_output import run
from measure_scale import measure, rank_records


def profile(args):
    data = {}
    with TemporaryDirectory() as folder:
        path = Path(folder)
        prepare_case(path, args.pre)
        for weighted, batch, volume in [(True, 2, 3), (True, 8, 64), (False, 8, 64)]:
            row = run(path, args.solver, weighted, batch, volume)
            for key in ("sample", "volume"):
                row[key] = rank_records(path, key, 2)
                for rank in range(2):
                    (path / f"{key}.{rank}").unlink()
            data[f"sampling_{weighted}_{batch}_{volume}"] = row
    data["moved"] = fixture(args.archives, args.pre, args.solver)
    for source in ("single", "same", "changed"):
        for method, count, bins in [
            ("check", 16, 4),
            ("time", 16, 4),
            ("frequency", 16, 4),
            ("frequency", 16, 12),
            ("frequency", 1, 12),
            ("time", 1, 4),
        ]:
            if source != "changed" and (method == "frequency" or count == 1):
                continue
            key = f"{source}_{method}_{count}_{bins}"
            stats = measure(args.archives, args.post, source, count, method, bins=bins)
            check("rank_stats" in stats, "apply E3-timing.patch for profiling")
            data[key] = stats
            print(
                key,
                *(
                    round(stats[k] * 1000, 2)
                    for k in (
                        "total_s",
                        "plan_s",
                        "geometry_s",
                        "rebind_s",
                        "integral_s",
                        "output_s",
                    )
                ),
                flush=True,
            )
    return data


def compare_signals(reference, signals):
    error = amplitude = phase = 0.0
    for a, b in zip(reference, signals, strict=True):
        error = max(error, float(np.max(np.abs(a - b))))
        if not np.iscomplexobj(a):
            a, b = np.fft.rfft(a), np.fft.rfft(b)
        amplitude = max(amplitude, float(np.max(np.abs(np.abs(a) - np.abs(b)))))
        active = np.abs(a) > 1e-10 * np.max(np.abs(a))
        if active.any():
            phase = max(phase, float(np.max(np.abs(np.angle(b[active] / a[active])))))
    return dict(max_abs=error, max_amplitude=amplitude, max_phase_rad=phase)


def check_limits(work, post):
    records = []
    # Two ranks own 3072 rows each. 12 bins require 576 KiB per receiver.
    stride = 3072 * 12 * 16
    for limit in (4, 32):
        result = measure(work, post, "changed", 16, "frequency", bins=12, limit=limit)
        cache = result["phase_cache_bytes"]
        check(result["peak_rank_bytes"] <= limit * 2**20, result)
        check(cache % stride == 0 and 0 < cache <= 16 * stride, result)
        check((cache == 16 * stride) == (limit == 32), result)
        check(not records or result["digest"] == records[0]["digest"], result)
        records.append(result)
    return records


def paired(args):
    data = {}
    for method, count, bins, ranks in [
        ("time", 16, 4, 2),
        ("frequency", 16, 4, 2),
        ("frequency", 16, 12, 2),
        ("frequency", 1, 12, 2),
        ("frequency", 16, 12, 1),
    ]:
        key = f"{method}_{count}_{bins}_{ranks}"
        runs = data[key] = []
        for repeat in range(3):
            for label, exe in [("before", args.baseline), ("after", args.post)][
                :: (-1 if repeat % 2 else 1)
            ]:
                signals = []
                stats = measure(
                    args.archives,
                    exe,
                    "changed",
                    count,
                    method,
                    ranks,
                    bins=bins,
                    signals=signals,
                )
                if not runs:
                    reference = signals
                stats.update(compare_signals(reference, signals))
                stats.update(label=label, repeat=repeat)
                check(
                    not runs or stats["digest"] == runs[0]["digest"],
                    (key, label, stats),
                )
                runs.append(stats)
                print(key, label, stats["integral_s"], stats["total_s"], flush=True)
    return data


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for option in ("archives", "post", "output", "baseline", "pre", "solver"):
        parser.add_argument(
            "--" + option, type=Path, required=option in ("archives", "post", "output")
        )
    parser.add_argument("--limits", action="store_true")
    args = parser.parse_args()
    if args.limits:
        results = check_limits(args.archives, args.post)
    elif args.baseline:
        results = paired(args)
    else:
        if not args.solver or not args.pre:
            parser.error("provide the timing solver and preprocessor")
        args.archives.mkdir()
        results = profile(args)
    args.output.write_text(json.dumps(results, indent=2) + "\n")
