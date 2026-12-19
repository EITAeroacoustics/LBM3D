"""Isolated M4 diagnostic. One mpirun at a time on the two designated GPUs."""

from pathlib import Path
import os
import subprocess
import sys

CASES = {
    "plain": ("base", 40),
    "stl": ("base", 10),
    "les": ("les", 40),
    "wall": ("les", 60),
}
LAUNCH = "mpirun --mca pml ucx --mca pml_ucx_tls any --mca btl ^uct --map-by ppr:1:numa --bind-to numa -np".split()


def measure(root, name, key, n, trial):
    width = CASES[name][1] * (4 if trial in range(3, 6) else 1)
    trace = trial == "trace"
    mode = "trace" if trace else "timer"
    job = root / "data" / f"{name}-{key}-{n}-{trial}"
    job.mkdir(parents=True)
    if name == "wall":
        config = (
            (Path(os.environ["LES_RUNTIME"]) / "inputs/h35-run.inputs")
            .read_text()
            .replace("= channel", f"= {root}/cases/wall/channel")
        )
    else:
        package = "stl" if name == "stl" else "tgv"
        nu = "0.02" if name == "stl" else "0.000025"
        config = f"package.directory = {root}/cases/{package}/package\nfluid.kinematic_viscosity = {nu}\n"
        if name == "les":
            config += "turbulence.model = smagorinsky\nturbulence.cs = 0.10\nturbulence.filter_width_ratio = 1\n"
    config += f"\nrun.max_steps = {16 if trace else 6 * width + 2}\nlog.metrics_interval_steps = 0\nlog.progress_interval_steps = 100000\n"
    if trace:
        config += "log.resource_usage = 1\n"
    (job / "run.inputs").write_text(config)
    print(job.name, flush=True)
    wrapper = root / "clean/Benchmarks/TGV3D/rank_gpu.py"
    with (job / "stdout").open("w") as log:
        result = subprocess.run(
            [
                *LAUNCH,
                str(n),
                sys.executable,
                "-B",
                wrapper,
                root / f"{key}-gpu" / mode,
                "--config",
                "run.inputs",
            ],
            cwd=job,
            stdout=log,
            stderr=subprocess.STDOUT,
            env=dict(os.environ, M4_WIDTH=str(width)),
        )
    if result.returncode or not all(
        (job / f"{mode}-{rank}.txt").exists() for rank in range(n)
    ):
        raise RuntimeError((job / "stdout").read_text()[-1800:])


def main(root, mode, cases):
    os.environ.update(
        CUDA_DEVICE_ORDER="PCI_BUS_ID",
        CUDA_VISIBLE_DEVICES="0,2",
        LBM_GPU_MAP="0,2",
        OMP_NUM_THREADS="1",
        OPENBLAS_NUM_THREADS="1",
        AMREX_THE_ARENA_INIT_SIZE="0",
    )
    trials = {"trace": ["trace"], "timer": range(3), "confirm": range(3, 6)}[mode]
    if mode == "confirm":
        cases = ["stl", "les"]
    monitors = []
    try:
        for query, fields in [
            (
                "gpu",
                "timestamp,index,uuid,utilization.gpu,memory.used,clocks.sm,temperature.gpu,power.draw",
            ),
            ("compute-apps", "timestamp,gpu_uuid,pid,process_name,used_memory"),
        ]:
            with (root / f"{mode}-{query}.csv").open("x") as out:
                monitors.append(
                    subprocess.Popen(
                        [
                            "nvidia-smi",
                            "-i",
                            "0,2",
                            f"--query-{query}={fields}",
                            "--format=csv,noheader,nounits",
                            "-lms",
                            "200",
                        ],
                        stdout=out,
                    )
                )
        for name in cases:
            for n in [2] if mode == "confirm" else [1, 2]:
                for trial in trials:
                    keys = [CASES[name][0], "clean"]
                    if trial != "trace" and (trial + n) % 2 == 0:
                        keys.reverse()
                    for key in keys:
                        measure(root, name, key, n, trial)
        if any(m.poll() is not None for m in monitors):
            raise RuntimeError("GPU telemetry failed")
    finally:
        for m in monitors:
            m.terminate()
            m.wait()


if __name__ == "__main__":
    main(Path(sys.argv[1]).resolve(), sys.argv[2], sys.argv[3:] or CASES)
