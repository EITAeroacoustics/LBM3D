"""R2 installed MPI observer and resource gates. Only the fixture uses CUDA."""

from observer_csv import write_observers
import argparse
import os
from pathlib import Path
import re
import subprocess
from tempfile import TemporaryDirectory

import h5py

from check_acceptance import check, group, invoke, surface
from check_geometry import BASE


def exercise(root, work):
    fixture = work / "storage.so"
    subprocess.run(
        [
            "c++",
            "-shared",
            "-fPIC",
            Path(__file__).with_name("storage_fixture.cpp"),
            "-ldl",
            "-o",
            fixture,
        ],
        check=True,
    )
    config = (
        BASE.replace("unused", "package")
        + "grid.max_block_size_cells = 16\ngrid.blocking_factors = 8 8 8\n"
    )
    config += surface(
        "box", "box", lower_corner="6.1 6.2 6.1", upper_corner="25.9 26.1 25.9"
    )
    config += surface(
        "tube", "cylinder", center="16.3 16.2 16", radius=5, axis="z", length=12.2
    )
    config += surface("ball", "sphere", center="16.3 16.2 16.1", radius=5)
    config += surface(
        "custom", "implicit", expression="25-(x-16.3)^2-(y-16.2)^2-(z-16.1)^2"
    )
    (work / "pre").write_text(config)
    invoke(work, 2, root / "lbm3d_preprocess", "--config", "pre", cpu=True)
    (work / "run").write_text(
        """package.directory = package
fluid.kinematic_viscosity = 0.01
run.max_steps = 48
fwh.output_directory = sound
fwh.reference_density = 1
fwh.reference_velocity = 0 0 0
"""
        + group(
            "g",
            "box tube ball custom",
            1,
            start_step=0,
            batch_frames=8,
            frames_per_file=32,
        )
    )
    invoke(work, 2, root / "lbm3d", "--config", "run")
    parent = work / "out"
    parent.mkdir()

    def launch(
        surfaces="box tube ball custom",
        positions="64 16 16 16 80 16",
        *,
        settings="",
        limit=None,
        error="",
        run=False,
        verify=False,
        ranks=2,
    ):
        write_observers(work, positions)
        # CSV diagnostics count physical lines, including a blank after the header.
        csv = work / "observers.csv"
        csv.write_text(csv.read_text().replace("\n", "\n\n", 1))
        (work / "post").write_text(f"""post.module = eitfwh
input.directory = sound
input.group = g
input.surfaces = {surfaces}
observer.file = observers.csv
output.file = out/result.h5
{settings}
""")
        cmd = ["mpirun", "--bind-to", "none", "-np", str(ranks)]
        if limit is not None:
            cmd += [
                "/usr/bin/env",
                f"LD_PRELOAD={fixture}",
                f"TEST_STORAGE_PARENT={parent}",
            ]
            if limit == "race":
                cmd += ["TEST_RESERVE_OUTPUT=out/result.h5"]
            elif limit != "unknown":
                cmd += [f"TEST_STORAGE_BYTES={limit}"]
        cmd += [
            root / "lbm3d_post",
            "--verify" if verify else "--config" if run else "--check-config",
            "post",
        ]
        before = set(parent.iterdir())
        result = subprocess.run(
            cmd,
            cwd=work,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            timeout=60,
            stdin=subprocess.DEVNULL,
        )
        log = result.stdout
        check(
            bool(result.returncode) == bool(error) and error in log,
            (cmd, error, log[:1800]),
        )
        if limit == "race":
            output = parent / "result.h5"
            partial = parent / "result.h5.partial"
            check(
                output.read_bytes() == b"" and partial.is_file(),
                "race overwrote final output",
            )
            check("unpublished" in log and "result.h5.partial" in log, log)
            output.unlink()
            partial.unlink()
        if error or not run:
            check(set(parent.iterdir()) == before, "preflight changed output directory")
        return log

    for filename in ("result.h5", "result.h5.partial"):
        path = parent / filename
        for link in (True, False):
            if link:
                path.symlink_to("absent")
            else:
                path.write_text("reserved")
            for execute in (False, True):
                launch("box", error="output exists out/" + filename, run=execute)
                check(
                    path.is_symlink() if link else path.read_text() == "reserved",
                    filename,
                )
            path.unlink()
    launch("box", limit="race", error="cannot publish output.file=", run=True)
    if os.geteuid() != 0:
        parent.chmod(0o555)
        try:
            launch("box", error="output directory not writable")
        finally:
            parent.chmod(0o755)
    with h5py.File(work / "sound/g/geometry.h5") as f:
        vertex = " ".join(map(str, f["surfaces/custom/vertices"][0]))
    for name, point in [
        ("box", "6 26 6"),
        ("tube", "16.3 16.2 22"),
        ("ball", "21.3 16.2 16.1"),
        ("custom", vertex),
    ]:
        launch(
            name,
            "64 16 16 " + point,
            error=f"surface={name} observer=1 id=mic_1 csv=observers.csv:4",
        )
        launch(name, "16 16 16", error="inside surface", run=True)
    # Outside the implicit sphere, yet inside its bounding box.
    launch("custom", "20 20 20")
    launch(
        "box",
        settings="resources.max_memory_mib_per_rank = 2\ninput.batch_frames = 48",
        error="reduce input.batch_frames",
    )
    launch("ball box", "23 16 16", error="surface=box observer=0", run=True)
    launch("box", "3 nope 2", error="observer=0 axis=y")
    launch(
        "box",
        settings="resources.max_memory_mib_per_rank = 0",
        error="invalid resources",
    )
    for execute in (False, True):
        launch(
            "box",
            settings="resources.max_memory_mib_per_rank = 1",
            error="exceeds resources",
            run=execute,
        )
    # Full-group verification must budget raw samples even without receivers.
    for limit, batch, reason in [
        (1, 8, "geometry_estimate_bytes"),
        (2, 48, "reduce input.batch_frames"),
    ]:
        launch(
            settings=f"resources.max_memory_mib_per_rank = {limit}\ninput.batch_frames = {batch}",
            verify=True,
            error=reason,
        )
    log = launch(
        "box",
        "16 16 16",
        settings="resources.max_memory_mib_per_rank = 32",
        verify=True,
    )
    check(
        log.count("EITFWH_MEMORY surface=") == 4
        and "receiver_bytes=0 output_bytes=0" in log
        and "CONFIG_OK" in log,
        log,
    )
    for settings in (
        "resources.max_memory_mib_per_rank = 32",
        "eitfwh.domain = frequency\neitfwh.bins = 0 1 2 3",
    ):

        def report(log):
            line = next(
                line for line in log.splitlines() if line.startswith("EITFWH_STORAGE ")
            )
            return {k: int(v) for k, v in re.findall(r"(\w+)=(\d+)", line)}

        values = report(launch(settings=settings))
        required = values["required_bytes"]
        check(
            required == values["payload_bytes"] + values["metadata_allowance"], values
        )
        if "bins" in settings:
            check(values["payload_bytes"] == 4 * 2 * 4 * 64, values)
        else:
            check(
                report(launch(settings=settings, ranks=1))["peak_rank_bytes"]
                > values["peak_rank_bytes"],
                values,
            )
            for execute in (False, True):
                launch(
                    settings=settings,
                    limit=required - 1,
                    error="deficit_bytes=1",
                    run=execute,
                )
            check(
                "status=unknown" in launch(settings=settings, limit="unknown"),
                "capacity unavailable",
            )
        actual = report(launch(settings=settings, limit=required, run=True))
        check(actual["peak_rank_bytes"] == values["peak_rank_bytes"], actual)
        output = parent / "result.h5"
        with h5py.File(output) as f:
            payload = sum(
                dataset.nbytes
                for face in f.values()
                for observer in face.values()
                for dataset in observer.values()
            )
            check(
                payload == actual["payload_bytes"] == values["payload_bytes"]
                and f.attrs["complete"] == 1,
                actual,
            )
        print(settings, values, "file_bytes", output.stat().st_size, flush=True)
        output.unlink()
    print("PASS R2 post resources", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("runtime", type=Path)
    args = parser.parse_args()
    os.environ.setdefault("LBM_GPU_MAP", os.environ.get("CUDA_VISIBLE_DEVICES", "0,1"))
    with TemporaryDirectory() as tmp:
        exercise(args.runtime.resolve() / "bin", Path(tmp))
