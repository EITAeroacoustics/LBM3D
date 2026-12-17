"""Validate the installed MPI postprocessor with the existing EITFWH fixtures."""

from observer_csv import write_observers
import json
from pathlib import Path
import shutil
import subprocess

import h5py
import numpy as np

from check_geometry import check


def reverse_surface(directory):
    """Change ownership in the child only, retaining the physical panels."""
    with h5py.File(directory / "geometry.h5", "r+") as file:
        face = file["surfaces/ball"]
        first = int(face.attrs["first_surfel"])
        n = int(face.attrs["surfel_count"])
        for key in ("area", "centroid", "cell", "surfel_id", "level", "patch_id"):
            face[key][:] = face[key][:][::-1]
        offsets = face["offsets"][:]
        loops = np.split(face["connectivity"][:], offsets[1:-1])
        face["connectivity"][:] = np.concatenate(loops[::-1])
        face["offsets"][1:] = np.cumsum(np.diff(offsets)[::-1])
    for path in directory.glob("samples_*.h5"):
        with h5py.File(path, "r+") as file:
            view = np.s_[:, first : first + n, :]
            file["samples"][view] = file["samples"][view][:, ::-1, :]


def post_test(folder, program):
    def execute(
        source,
        target,
        method="central4",
        ranks=2,
        batch=16,
        check_only=False,
        error=None,
        bins=None,
    ):
        write_observers(folder, "64 16 16 16 80 16")
        text = f"""post.module = eitfwh
input.directory = {source}
input.group = wave
observer.file = observers.csv
input.batch_frames = {batch}
output.file = {target}
"""
        if bins is not None:
            text += (
                "eitfwh.domain = frequency\neitfwh.bins = "
                + " ".join(map(str, bins))
                + "\n"
            )
        elif method is not None:
            text += f"eitfwh.derivative = {method}\n"
        if source not in ("analytic", "harmonic"):
            text += "input.surfaces = ball\n"
        (folder / "post.inputs").write_text(text)
        proc = subprocess.run(
            [
                "mpirun",
                "--bind-to",
                "none",
                "-np",
                str(ranks),
                program,
                "--check-config" if check_only else "--config",
                "post.inputs",
            ],
            cwd=folder,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            stdin=subprocess.DEVNULL,
            timeout=90,
        )
        check(
            proc.returncode == 0
            if not error
            else proc.returncode != 0 and error in proc.stdout,
            proc.stdout[-1800:],
        )
        if check_only:
            check(
                not (folder / target).exists()
                and not (folder / (target + ".partial")).exists(),
                "precheck wrote files",
            )

    def difference(a, b):
        maximum = 0.0
        with h5py.File(folder / a) as left, h5py.File(folder / b) as right:
            check(
                set(left) == set(right)
                and left.attrs["complete"] == right.attrs["complete"] == 1,
                "format",
            )
            for name in left:
                for receiver in ("0", "1"):
                    for field in ("time", "p_total", "p_thickness", "p_loading"):
                        path = f"{name}/{receiver}/{field}"
                        x, y = left[path][:], right[path][:]
                        check(
                            x.shape == y.shape
                            and np.isfinite(x).all()
                            and np.isfinite(y).all(),
                            path,
                        )
                        if field == "time":
                            check(np.allclose(x, y, atol=1e-12, rtol=0), path)
                        else:
                            maximum = max(maximum, float(abs(x - y).max()))
        check(maximum < 1e-16, (a, b, maximum))
        return maximum

    execute("analytic", "unused.h5", check_only=True)
    report = {}
    for method, periods in [
        ("central2", 143),
        ("central4", 141),
    ]:
        target = method + ".h5"
        execute("analytic", target, method)
        execute("analytic", "serial-" + target, method, 1, 1)
        stats = {"max_parallel_error": difference(target, "serial-" + target)}
        if method == "central4":
            stats["max_reference_error"] = difference(target, "analytic.h5")
        with h5py.File(folder / target) as file:
            check(
                file.attrs["derivative"].decode() == method
                and file.attrs["layout_version"] == 1,
                "method",
            )
            for name in file:
                for key in file[name]:
                    g = file[name][key]
                    radius = np.linalg.norm(g.attrs["position"] - 16)
                    phase = 2 * np.pi / 16 * (radius - g["time"][:] / np.sqrt(3))
                    y = g["p_total"][:] * radius / 1.0e-5
                    a, b = np.linalg.lstsq(
                        np.column_stack((np.cos(phase), np.sin(phase))), y, rcond=None
                    )[0]
                    gain = float(np.hypot(a, b))
                    angle = float(np.degrees(np.arctan2(-b, a)))
                    check(
                        len(y) == periods and abs(gain - 1) < 0.04 and abs(angle) < 0.6,
                        (method, name, key),
                    )
                    stats[name + "/" + key] = dict(
                        frames=len(y), gain=gain, phase_deg=angle
                    )
        report[method] = stats
    execute("analytic", "default.h5", method=None)
    report["default_error"] = difference("default.h5", "central4.h5")
    with (
        h5py.File(folder / "default.h5") as default,
        h5py.File(folder / "central4.h5") as explicit,
    ):
        check(default.attrs["derivative"] == b"central4", "wrong default scheme")
        for name in default:
            for observer in default[name]:
                for field in default[name][observer]:
                    key = f"{name}/{observer}/{field}"
                    check(default[key][:].tobytes() == explicit[key][:].tobytes(), key)
    execute(
        "analytic",
        "bad.h5",
        method="bad",
        check_only=True,
        error="invalid eitfwh.derivative",
    )
    execute("analytic", "central4.h5", error="output exists")
    shutil.copytree(folder / "resume", folder / "reordered")
    reverse_surface(folder / "reordered/wave")
    execute("wave", "full.h5", ranks=1)
    execute("reordered", "joined.h5", batch=3)
    report["rebinding_error"] = difference("full.h5", "joined.h5")
    from check_frequency import frequency_test

    report["spectrum"] = frequency_test(folder, execute)
    with h5py.File(folder / "reordered/wave/samples_000000.h5", "r+") as f:
        f["level_step"][0] += 1
    execute("reordered", "invalid.h5", check_only=True, error="incorrect time axis")
    with h5py.File(folder / "analytic/wave/samples_000002.h5", "r+") as f:
        original = f["samples"][0, 0, 0]
        f["samples"][0, 0, 0] = np.nan
    execute("analytic", "failed.h5", error="nonphysical sample")
    check(not (folder / "failed.h5").exists(), "published failed result")
    with h5py.File(folder / "analytic/wave/samples_000002.h5", "r+") as f:
        f["samples"][0, 0, 0] = original
    missing = folder / "analytic/wave/samples_000003.h5"
    missing.rename(folder / "offline.h5")
    execute("analytic", "missing.h5", check_only=True, error="samples_000003.h5")
    (folder / "offline.h5").rename(missing)
    return report


if __name__ == "__main__":
    import argparse
    from tempfile import TemporaryDirectory

    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("fixture", "post", "output"):
        parser.add_argument(key, type=Path)
    args = parser.parse_args()
    with TemporaryDirectory() as directory:
        root = Path(directory)
        for key in ("analytic", "wave", "resume", "harmonic"):
            shutil.copytree(args.fixture / key, root / key)
        shutil.copyfile(args.fixture / "analytic.h5", root / "analytic.h5")
        metrics = post_test(root, args.post.resolve())
    args.output.write_text(json.dumps(metrics, indent=2) + "\n")
    print("PASS native EITFWH", metrics["rebinding_error"])
