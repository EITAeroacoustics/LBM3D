"""Check an installed CPU+CUDA Runtime on one GPU, then two GPUs."""

import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory

import h5py
import numpy as np

from check_acceptance import check, invoke
from check_sampling import WRAPPER


def rejected(work, command, expected):
    result = subprocess.run(
        command,
        cwd=work,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        timeout=90,
    )
    check(result.returncode != 0 and expected in result.stdout, result.stdout[-1800:])


def acoustics(root, work, legacy=False):
    share = root / "share/lbm3d/FWH"
    post = root / "bin/lbm3d_post"
    for filename in ("post.inputs", "frequency.inputs", "observers.csv"):
        shutil.copyfile(share / filename, work / filename)
    coverage = "legacy_missing_digest" if legacy else "sealed"
    metrics = {}
    for config, name in [("post.inputs", "pressure"), ("frequency.inputs", "spectrum")]:
        output = work / (name + ".h5")
        before = set(work.iterdir())
        for mode in ("--check-config", "--verify"):
            log = invoke(work, 2, post, mode, config, cpu=True)
            check(
                "CONFIG_OK" in log
                and "coverage=" + coverage in log
                and set(work.iterdir()) == before,
                log[-1200:],
            )
        invoke(work, 2, post, "--config", config, cpu=True)
        peak = 0.0
        with h5py.File(output) as f:
            check(
                f.attrs["complete"] == 1
                and f.attrs["source_frames"] == 109
                and "effective_config" in f.attrs,
                list(f.attrs),
            )
            for face in ("near", "far"):
                for i, label in enumerate(("downstream", "side")):
                    g = f[f"{face}/{i}"]
                    check(g.attrs["observer_id"].decode() == label, label)
                    if name == "spectrum":
                        check(np.array_equal(g["bin"][:], np.arange(7)), face)
                        np.testing.assert_allclose(
                            g["frequency"][:], np.arange(7) / 27.25, rtol=1e-14, atol=0
                        )
                        pressure = g["p_total_real"][:] + 1j * g["p_total_imag"][:]
                    else:
                        pressure = g["p_total"][:]
                        check(
                            len(pressure) > 1 and len(g["time"]) == len(pressure), face
                        )
                        np.testing.assert_allclose(
                            np.diff(g["time"][:]), 0.25, rtol=0, atol=1e-12
                        )
                    check(np.isfinite(pressure).all(), face)
                    peak = max(peak, float(abs(pressure).max()))
        check(peak < 1e-8, (name, peak))
        metrics[name] = peak
    return metrics


def recovery(root, work):
    # The child authorizes only the first volume, regardless of the parent's tail.
    parent = work / "sound-01"
    (parent / "Complete").unlink()
    (parent / "wake/samples_000001.h5").unlink()
    volume = parent / "wake/samples_000000.h5"
    trusted = volume.read_bytes()
    (work / "verify").write_text(
        "post.module = eitfwh\ninput.directory = sound-02\nobserver.file = observers.csv\n"
    )
    shutil.copyfile(root / "share/lbm3d/FWH/observers.csv", work / "observers.csv")
    post = root / "bin/lbm3d_post"
    reader = root / "share/lbm3d/Tools/read_fwh.py"

    def verify():
        text = subprocess.check_output(
            [sys.executable, reader, "sound-02"], cwd=work, text=True, timeout=60
        )
        check("sequence_frames 9" in text and "mode=full sealed" in text, text)
        log = invoke(work, 2, post, "--verify", "verify", cpu=True)
        check("mode=full coverage=sealed" in log and "CONFIG_OK" in log, log[-900:])

    verify()
    with h5py.File(volume, "r+") as h:
        h["samples"][0, 0, 1] += 0.001
    rejected(work, [sys.executable, reader, "sound-02"], "checksum")
    rejected(
        work,
        ["mpirun", "--bind-to", "none", "-np", "2", post, "--verify", "verify"],
        "checksum",
    )
    volume.write_bytes(trusted)
    verify()


def migration(root, old, work, current):
    for name in ("preprocess", "run", "continue", "acoustic"):
        f = name + ".inputs"
        shutil.copyfile(old / "share/lbm3d/FWH" / f, work / f)
        cpu = name == "preprocess"
        invoke(
            work,
            1,
            old / "bin" / ("lbm3d_preprocess" if cpu else "lbm3d"),
            "--config",
            f,
            cpu=cpu,
        )
    check(
        (work / "state_26/FwhSegments")
        .read_text()
        .startswith("LBM3D_FWH_SEGMENTS_V2 "),
        "need genuine V2 checkpoint",
    )
    with h5py.File(work / "package-fwh/Fwh/Geometry.h5") as h:
        check(h.attrs["layout_version"] == 2, "need sublayout 2")
    text = subprocess.check_output(
        [sys.executable, root / "share/lbm3d/Tools/read_fwh.py", "sound-02"],
        cwd=work,
        text=True,
        timeout=60,
    )
    check("legacy_missing_digest" in text and "sequence_frames 9" in text, text)
    template = (
        (root / "share/lbm3d/FWH/continue.inputs")
        .read_text()
        .replace("sound-02", "blocked")
    )
    for package, reason in [
        ("package-fwh", "Layout 3 with shape identity required"),
        (str(current / "package-fwh"), "Incompatible or incomplete checkpoint"),
    ]:
        (work / "restart").write_text(template.replace("package-fwh", package))
        for mode in ("--check-config", "--config"):
            rejected(
                work,
                [
                    "mpirun",
                    "--bind-to",
                    "none",
                    "-np",
                    "2",
                    sys.executable,
                    WRAPPER,
                    root / "bin/lbm3d",
                    mode,
                    "restart",
                ],
                reason,
            )
            check(
                not (work / "blocked").exists(),
                "incompatible restart published a child",
            )
    return acoustics(root, work, legacy=True)


def validate(root, work):
    share = root / "share/lbm3d"
    reader = share / "Tools/read_fwh.py"
    for name in ("preprocess", "run", "continue"):
        input_file = name + ".inputs"
        shutil.copyfile(share / "FWH" / input_file, work / input_file)
        cpu = name == "preprocess"
        exe = root / "bin" / ("lbm3d_preprocess" if cpu else "lbm3d")
        target = (
            work
            / {"preprocess": "package-fwh", "run": "sound-01", "continue": "sound-02"}[
                name
            ]
        )
        n = 1 if name == "run" else 2
        log = invoke(work, n, exe, "--check-config", input_file, cpu=cpu)
        check("CONFIG_OK" in log and not target.exists(), name)
        invoke(work, n, exe, "--config", input_file, cpu=cpu)
        check((target / "Complete").exists(), name)
    # The reader sees only the two acoustic directories and its installed module.
    acoustic = work / "relocated"
    acoustic.mkdir()
    for name in ("sound-01", "sound-02"):
        (work / name).rename(acoustic / name)
    log = subprocess.check_output(
        [sys.executable, reader, "sound-02"],
        cwd=acoustic,
        text=True,
        env=dict(os.environ, PYTHONDONTWRITEBYTECODE="1"),
    )
    check("rows 3584 parts 1 frames 4 sequence_frames 9" in log, log)
    import importlib.util

    spec = importlib.util.spec_from_file_location("installed_reader", reader)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    series = module.Series(acoustic / "sound-02", "wake")
    errors = []
    flux = []
    closure = []
    with h5py.File(series.path / "geometry.h5") as file:
        for name, span in series.spans.items():
            face = file["surfaces"][name]
            points = face["vertices"][:][face["connectivity"][:]]
            points -= points[0].copy()
            offsets = face["offsets"][:]
            adjacent = np.roll(points, -1, axis=0)
            adjacent[offsets[1:] - 1] = points[offsets[:-1]]
            vector = 0.5 * np.add.reduceat(
                np.cross(points, adjacent), offsets[:-1], axis=0
            )
            closure.append(float(np.linalg.norm(vector.sum(axis=0))))
            for step, time, frame in series.frames(name):
                check(
                    time == step / 4 and frame.shape == (span.stop - span.start, 4),
                    name,
                )
                errors.append(float(abs(frame - [1, 0.02, 0, 0]).max()))
                flux.append(
                    float(
                        abs(np.sum(frame[:, 0] * np.sum(frame[:, 1:] * vector, axis=1)))
                    )
                )
    check(
        len(flux) == 18
        and max(errors) < 1e-8
        and max(closure) < 1e-12
        and max(flux) < 1e-11,
        "uniform closure",
    )
    recovery(root, acoustic)
    shutil.copyfile(share / "FWH/acoustic.inputs", work / "acoustic.inputs")
    preflight = invoke(work, 1, root / "bin/lbm3d", "--check-config", "acoustic.inputs")
    check("CONFIG_OK" in preflight and not (work / "sound-long").exists(), "read-only")
    invoke(work, 1, root / "bin/lbm3d", "--config", "acoustic.inputs")
    return dict(
        peaks=acoustics(root, work),
        reader=log.strip(),
        max_macro_error=max(errors),
        max_area_closure=max(closure),
        max_net_mass_flux=max(flux),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--legacy-runtime", type=Path)
    args = parser.parse_args()
    with TemporaryDirectory() as tmp:
        result = validate(args.root.resolve(), Path(tmp))
        if args.legacy_runtime:
            with TemporaryDirectory() as old:
                result["legacy_peaks"] = migration(
                    args.root.resolve(),
                    args.legacy_runtime.resolve(),
                    Path(old),
                    Path(tmp),
                )
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print("PASS", result)
