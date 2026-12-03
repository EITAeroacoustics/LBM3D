"""Plot normalized sphere force histories and the selected statistics window."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import matplotlib.pyplot as plt


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("loads", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--reynolds", type=int, required=True)
    parser.add_argument("--reference-drag", type=float, required=True)
    parser.add_argument("--reference-lift", type=float, required=True)
    parser.add_argument("--window-start", type=float, required=True)
    args = parser.parse_args()
    with args.loads.open(newline="") as stream:
        rows = [row for row in csv.DictReader(stream) if float(row["tstar"]) >= 2.0]
    if not rows:
        raise ValueError("The sphere load series is empty")
    time = [float(row["tstar"]) for row in rows]
    drag = [float(row["drag"]) for row in rows]
    lift_y = [float(row["lift_y"]) for row in rows]
    lift_z = [float(row["lift_z"]) for row in rows]
    fig, axes = plt.subplots(
        2, 1, figsize=(9, 5.5), sharex=True, constrained_layout=True
    )
    axes[0].plot(time, drag, color="#17688a", linewidth=1.2, label="LBM3D")
    axes[0].axhline(
        args.reference_drag, color="#ad582e", linestyle="--", label="Reference"
    )
    axes[0].set_ylabel("$C_D$")
    axes[0].legend(fontsize=8, loc="upper right")
    axes[1].plot(time, lift_y, color="#17688a", linewidth=1.2, label="$C_{L,y}$")
    axes[1].plot(time, lift_z, color="#6b8a3a", linewidth=1.0, label="$C_{L,z}$")
    axes[1].axhline(
        args.reference_lift,
        color="#ad582e",
        linestyle="--",
        label="Reference magnitude",
    )
    axes[1].axhline(-args.reference_lift, color="#ad582e", linestyle="--")
    axes[1].set(xlabel="$tU_\\infty/D$", ylabel="Lift coefficient")
    axes[1].legend(fontsize=8, loc="upper right")
    for axis in axes:
        axis.axvspan(args.window_start, time[-1], color="#b9d6e2", alpha=0.25)
        axis.grid(alpha=0.25)
    fig.suptitle(f"Sphere, Re={args.reynolds}")
    fig.savefig(args.output, dpi=200)
    plt.close(fig)


if __name__ == "__main__":
    main()
