"""Plot mixed precision TGV time histories against the pinned Re=1600 DNS table."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from T07_dns_re1600 import U0, dns_table, interpolate, parse_log


def solver_series(log_path: Path, grid: int, reference: list) -> tuple:
    rows = parse_log(log_path, grid)
    time = [row["time"] * U0 for row in rows]
    energy = [row["mean_kinetic"] / U0**2 for row in rows]
    dissipation = [
        -(energy[index + 1] - energy[index - 1]) / (time[index + 1] - time[index - 1])
        for index in range(1, len(rows) - 1)
    ]
    reference_time = [row[0] for row in reference]
    energy_error = [
        100
        * (value - interpolate(reference, reference_time, time[index], 1))
        / interpolate(reference, reference_time, time[index], 1)
        for index, value in enumerate(energy)
    ]
    return time, energy, dissipation, energy_error


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--log-128", type=Path, required=True)
    parser.add_argument("--log-256", type=Path, required=True)
    parser.add_argument("--log-512", type=Path, required=True)
    parser.add_argument("--output-prefix", type=Path, required=True)
    args = parser.parse_args()

    reference = dns_table(args.reference)
    plotted_reference = [row for row in reference if row[0] <= 10.0]
    fig, axes = plt.subplots(
        3, 1, figsize=(9, 10), sharex=True, gridspec_kw={"height_ratios": [1, 1, 0.72]}
    )
    colors = {128: "#D55E00", 256: "#0072B2", 512: "#009E73"}

    axes[0].plot(
        [row[0] for row in plotted_reference],
        [row[1] for row in plotted_reference],
        color="#252525",
        linewidth=2.2,
        label="DNS 512³",
    )
    axes[1].plot(
        [row[0] for row in plotted_reference],
        [row[2] for row in plotted_reference],
        color="#252525",
        linewidth=2.2,
    )
    logs = {128: args.log_128, 256: args.log_256, 512: args.log_512}
    for grid, log_path in logs.items():
        time, energy, dissipation, energy_error = solver_series(
            log_path, grid, reference
        )
        label = f"LBM {grid}³"
        axes[0].plot(
            time, energy, color=colors[grid], linewidth=1.7, linestyle="--", label=label
        )
        axes[1].plot(
            time[1:-1], dissipation, color=colors[grid], linewidth=1.7, linestyle="--"
        )
        axes[2].plot(
            time, energy_error, color=colors[grid], linewidth=1.7, linestyle="--"
        )

    axes[0].set_ylabel(r"Kinetic energy $E/U_0^2$")
    axes[1].set_ylabel(r"Dissipation $-d(E/U_0^2)/d(tU_0/L)$")
    axes[2].set_ylabel("Energy error vs DNS (%)")
    axes[2].set_xlabel(r"Dimensionless time $tU_0/L$")
    axes[2].axhline(0, color="#777777", linewidth=0.9)
    axes[2].set_xlim(0, 10)
    for axis in axes:
        axis.grid(True, color="#dddddd", linewidth=0.6)
        axis.set_axisbelow(True)
    axes[0].legend(loc="upper right", frameon=False, ncol=4)
    fig.suptitle("Taylor–Green vortex  ·  Re=1600  ·  Ma≈0.069", fontsize=15)
    fig.text(
        0.5,
        0.012,
        "LBM: FP64 arithmetic / FP32 rest-deviation storage; "
        "DNS: dealiased 512³ pseudo-spectral reference",
        ha="center",
        fontsize=9,
        color="#555555",
    )
    fig.tight_layout(rect=(0, 0.03, 1, 0.96))

    args.output_prefix.parent.mkdir(parents=True, exist_ok=True)
    for suffix in (".png", ".pdf"):
        output = args.output_prefix.with_suffix(suffix)
        fig.savefig(output, dpi=200, bbox_inches="tight")
        print(output)
    plt.close(fig)


if __name__ == "__main__":
    main()
