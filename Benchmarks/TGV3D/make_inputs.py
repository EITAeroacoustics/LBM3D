"""Generate a TGV3D input from the checked-in 64^3 reference input."""

import argparse
import re
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("physics", "strong", "weak", "capacity"))
    parser.add_argument("n", type=int, help="cells per edge of the cubic grid")
    parser.add_argument("output", type=Path)
    parser.add_argument("--ranks", type=int, choices=(1, 2, 4))
    args = parser.parse_args()

    if args.n < 8 or args.n % 8:
        parser.error("n must be a positive multiple of the blocking factor 8")
    if args.mode == "weak" and args.ranks is None:
        parser.error("weak scaling requires --ranks")

    if args.mode == "physics":
        # dt = dx = 64/n; both grids reach physical times 32 and 64.
        max_step = args.n
        stop_time = "64"
    else:
        max_step = 60 if args.mode in ("strong", "weak") else 10
        stop_time = "1.e30"

    text = Path(__file__).with_name("inputs_physics_64").read_text()
    if args.mode in ("strong", "weak"):
        header = (
            f"# D3Q19 periodic TGV {args.mode} scaling: "
            f"{args.n}^3 cells {'total' if args.mode == 'strong' else 'per GPU'}.\n"
            "# 10 warmup + 50 timed steps; no full-field output.\n"
        )
        text = header + "".join(text.splitlines(keepends=True)[2:])
    changes = {
        "max_step": str(max_step),
        "stop_time": stop_time,
        "amr.n_cell": (
            f"{args.n} {args.n} {args.n * args.ranks}"
            if args.mode == "weak"
            else f"{args.n} {args.n} {args.n}"
        ),
    }
    if args.mode == "weak":
        changes["geometry.prob_hi"] = f"64 64 {64 * args.ranks}"
    for key, value in changes.items():
        text, count = re.subn(rf"(?m)^{re.escape(key)}\s*=.*$", f"{key} = {value}", text)
        if count != 1:
            raise RuntimeError(f"expected one setting for {key}, found {count}")

    args.output.write_text(text)


if __name__ == "__main__":
    main()
