"""Plot Re=100 sphere drag and wake grid trends from a T27 JSON report."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    report = json.loads(args.report.read_text())
    inverse_diameter = [1.0 / diameter for diameter in report["diameters"]]
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.8), constrained_layout=True)
    for axis, key, label in zip(
        axes,
        ("drag", "wake"),
        ("Drag coefficient $C_D$", "Recirculation length $L/D$"),
    ):
        data = report[key]
        axis.plot(
            inverse_diameter,
            data["values"],
            "o-",
            color="#17688a",
            label="LBM3D",
        )
        for diameter, x, value in zip(
            report["diameters"], inverse_diameter, data["values"]
        ):
            axis.annotate(
                f"D={diameter:g}",
                (x, value),
                xytext=(-38, -16) if x == max(inverse_diameter) else (4, 6),
                textcoords="offset points",
                fontsize=8,
            )
        axis.axhline(
            data["reference"], color="#ad582e", linestyle="--", label="Reference"
        )
        if data["zero_grid_limit"] is not None:
            axis.scatter(
                [0.0],
                [data["zero_grid_limit"]],
                marker="x",
                s=60,
                color="#17688a",
                label="Three-grid extrapolation",
            )
        axis.set(xlabel="$1/D$ (cell$^{-1}$)", ylabel=label)
        axis.grid(alpha=0.25)
        axis.legend(fontsize=8)
    fig.savefig(args.output, dpi=200)
    plt.close(fig)


if __name__ == "__main__":
    main()
