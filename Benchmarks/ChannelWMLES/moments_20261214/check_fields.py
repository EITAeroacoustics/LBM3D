"""Compare response digests and AA bytes on the two V20 vector-return cases."""

import argparse
import hashlib
import json
from pathlib import Path
import re
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "Benchmarks/Refinement"))
from T27_fixed_refinement import RANK_WRAPPER, run_stream  # noqa: E402


def run(package, binary, ranks, cells, steps, nu, log_path):
    command = [
        "mpirun",
        "--bind-to",
        "none",
        "-np",
        str(ranks),
        "python3",
        str(RANK_WRAPPER),
        str(binary),
        f"package.path={package}",
        f"physics.nu={nu}",
        f"test.steps={steps}",
        "test.smagorinsky_cs=0.16",
        "test.wall_feedback=1",
        "amrex.the_arena_init_size=0",
    ]
    devices = {1: "0", 2: "0,2", 4: "0,1,2,3"}[ranks]
    size = sum(cells) * 19 * 4
    try:
        code, log, data = run_stream(
            command, devices, size, log_path, 360, "LBM_REFINEMENT_FIELD_FIFO"
        )
    except RuntimeError as error:
        raise RuntimeError(log_path.read_text()[-2000:]) from error
    marker = (
        f"HIERARCHY_FIELD_BITS levels=4 cells={','.join(map(str, cells))} bytes={size}"
    )
    live = re.findall(r"WALL_LIVE step=(\d+) peak=\S+ digest=(\d+)", log)
    if (
        code
        or len(data) != size
        or marker not in log
        or [int(step) for step, _ in live] != list(range(8 * steps))
    ):
        raise RuntimeError(log[-1600:])
    return dict(
        field_sha256=hashlib.sha256(data).hexdigest(),
        live_sha256=hashlib.sha256("\n".join(x for _, x in live).encode()).hexdigest(),
    )


def check(args):
    if args.case == "FixedSTL":
        cells, steps, nu = [32**3] * 4, 10, 0.02
    else:
        cells, steps, nu = [192 * 96 * 96, 81920, 159296, 132224], 1, 0.0048
    report = dict(
        case=args.case,
        header_sha256=hashlib.sha256(
            (args.package / "Header").read_bytes()
        ).hexdigest(),
        cells=cells,
        fine_steps=8 * steps,
        binaries={},
        runs=[],
    )
    with tempfile.TemporaryDirectory() as work:
        for name, binary, counts in (
            ("old", args.old, (4,)),
            ("new", args.new, (4, 2, 1)),
        ):
            report["binaries"][name] = hashlib.sha256(binary.read_bytes()).hexdigest()
            for ranks in counts:
                row = run(
                    args.package,
                    binary,
                    ranks,
                    cells,
                    steps,
                    nu,
                    Path(work) / "run.log",
                )
                if report["runs"] and row != report["runs"][0]["digests"]:
                    raise AssertionError((name, ranks, row, report["runs"][0]))
                report["runs"].append(dict(build=name, ranks=ranks, digests=row))
                print(args.case, name, ranks, row, file=sys.stderr, flush=True)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("case", choices=("FixedSTL", "D48"))
    parser.add_argument("package", type=Path)
    parser.add_argument("old", type=Path)
    parser.add_argument("new", type=Path)
    print(json.dumps(check(parser.parse_args()), indent=2))
