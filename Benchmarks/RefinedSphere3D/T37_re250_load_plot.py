"""Plot diagnostic Re=250 sphere loads from a T35 loads.csv file."""

from __future__ import annotations

import argparse
import csv
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def read_loads(path: Path) -> tuple[list[float], list[float], list[float]]:
    with path.open(newline="") as file:
        reader = csv.DictReader(file)
        required = {"tstar", "cd", "cl_y", "cl_z"}
        if not required.issubset(reader.fieldnames or []):
            raise ValueError(f"{path} must contain {', '.join(sorted(required))}")
        rows = list(reader)

    if not rows:
        raise ValueError(f"{path} contains no load samples")

    time = [float(row["tstar"]) for row in rows]
    drag = [float(row["cd"]) for row in rows]
    lateral_lift = [math.hypot(float(row["cl_y"]), float(row["cl_z"])) for row in rows]
    if not all(
        math.isfinite(value)
        for series in (time, drag, lateral_lift)
        for value in series
    ):
        raise ValueError(f"{path} contains nonfinite load samples")
    return time, drag, lateral_lift


def plot_loads(
    time: list[float],
    drag: list[float],
    lateral_lift: list[float],
    output_png: Path,
    output_pdf: Path | None,
    reference_cd: float | None,
    reference_cl: float | None,
    window_start: float | None,
    window_end: float | None,
) -> None:
    figure, axes = plt.subplots(2, 1, figsize=(8, 6), sharex=True, layout="constrained")
    axes[0].plot(time, drag, label="Computed $C_D$", color="tab:blue")
    axes[1].plot(
        time, lateral_lift, label=r"Computed $|C_{L,\perp}|$", color="tab:orange"
    )

    for axis, reference, symbol in zip(
        axes, (reference_cd, reference_cl), ("$C_D$", r"$|C_{L,\perp}|$")
    ):
        if reference is not None:
            axis.axhline(
                reference,
                color="tab:red",
                linestyle="--",
                linewidth=1.2,
                label=f"Reference {symbol} = {reference:g}",
            )
        if window_start is not None:
            axis.axvline(window_start, color="0.45", linestyle=":", linewidth=1)
        if window_end is not None:
            axis.axvline(window_end, color="0.45", linestyle=":", linewidth=1)
        if window_start is not None and window_end is not None:
            axis.axvspan(window_start, window_end, color="0.5", alpha=0.12)
        axis.grid(alpha=0.2)
        axis.legend(loc="best")

    axes[0].set_ylabel("Drag coefficient $C_D$")
    axes[1].set_ylabel(r"Lateral lift magnitude $|C_{L,\perp}|$")
    axes[1].set_xlabel(r"Convective time $t^*=tU_\infty/D$")
    figure.suptitle("Re=250 sphere load history — diagnostic, not acceptance")
    figure.savefig(output_png, dpi=180)
    if output_pdf is not None:
        figure.savefig(output_pdf)
    plt.close(figure)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("loads_csv", type=Path, help="T35 loads.csv")
    parser.add_argument("output_png", type=Path)
    parser.add_argument("--output-pdf", type=Path)
    parser.add_argument("--reference-cd", type=float)
    parser.add_argument(
        "--reference-cl", type=float, help="Reference lateral lift magnitude"
    )
    parser.add_argument("--window-start-tstar", type=float)
    parser.add_argument("--window-end-tstar", type=float)
    args = parser.parse_args()

    window_start = args.window_start_tstar
    window_end = args.window_end_tstar
    if (
        window_start is not None
        and window_end is not None
        and window_start >= window_end
    ):
        parser.error("--window-start-tstar must be less than --window-end-tstar")

    time, drag, lateral_lift = read_loads(args.loads_csv)
    plot_loads(
        time,
        drag,
        lateral_lift,
        args.output_png,
        args.output_pdf,
        args.reference_cd,
        args.reference_cl,
        window_start,
        window_end,
    )


if __name__ == "__main__":
    main()
