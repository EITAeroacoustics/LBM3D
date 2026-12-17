"""F4 production writer vs V21 geometry and a single-GPU in-memory receiver."""

import argparse
import hashlib
import os
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory

import h5py
import numpy as np
from check_geometry import BASE, check, matrix, surface
from check_package import fixed
from check_sampling import WRAPPER, group, nested

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "Tools"))
from read_fwh import Series, manifest  # noqa: E402

REFERENCE = "fwh.reference_density = 1\nfwh.reference_velocity = 0 0 0\n"


def verify(root, case, label):
    series = Series(root, label)
    order = {}
    keys = {}
    with (
        h5py.File(series.path / "geometry.h5") as out,
        h5py.File(case / "Fwh/Geometry.h5") as package,
    ):
        for name in series.spans:
            face = out["surfaces"][name]
            src = package["surfaces"][name]
            for attr in face.attrs:
                if attr != "first_surfel":
                    check(np.array_equal(face.attrs[attr], src.attrs[attr]), attr)
            ids = face["surfel_id"][:]
            keys[name] = ids.astype(np.uint64)
            here = order[name] = np.argsort(ids)
            there = np.argsort(src["surfel_id"][:])
            for field in ("surfel_id", "area", "cell", "level", "centroid", "patch_id"):
                check(
                    face[field][:][here].tobytes() == src[field][:][there].tobytes(),
                    field,
                )

            def topology(data, permutation):
                vid = data["vertex_id"][:]
                start = data["offsets"][:]
                counts = np.diff(start)[permutation]
                v = vid[data["connectivity"][:]]
                positions = np.arange(len(v)) + np.repeat(
                    start[permutation] - (np.cumsum(counts) - counts), counts
                )
                return (
                    counts.tobytes(),
                    v[positions].tobytes(),
                    data["vertices"][:][np.argsort(vid)].tobytes(),
                )

            check(topology(face, here) == topology(src, there), name)
    frames = {}
    hashes = {}
    for step, time, values in series.frames():
        digest = hashlib.sha256()
        # Independently reproduce the F3 in-memory receiver's keyed checksum.
        checksum = 0
        for name, span in series.spans.items():
            digest.update(values[span][order[name]].tobytes())
            prime = 1099511628211
            seed = 14695981039346656037
            for byte in name.encode():
                seed = ((seed ^ byte) * prime) % (1 << 64)
            rows = (keys[name] ^ np.uint64(seed)) * np.uint64(prime)
            for component in values[span].view(np.uint64).T:
                rows = (rows ^ component) * np.uint64(prime)
            checksum ^= int(np.bitwise_xor.reduce(rows))
        frames[step, time] = digest.hexdigest()
        hashes[label, step] = checksum
    return series.token["geometry_id"], frames, hashes


def exercise(args, work):
    def invoke(n, binary, *options, reason=None, failure=False):
        cmd = [args.mpiexec, "--bind-to", "none", "-np", str(n)]
        if binary != args.preprocess:
            cmd += ["python3", WRAPPER]
        env = dict(os.environ, OMP_NUM_THREADS="2", LBM_GPU_MAP=args.gpus)
        if failure:
            env["LBM_TEST_FWH_FAIL_WRITE_RANK"] = "1"
        result = subprocess.run(
            [*cmd, binary, *map(str, options)],
            cwd=work,
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            timeout=300,
        )
        log = result.stdout
        check(
            result.returncode == 0
            if reason is None
            else result.returncode != 0 and reason in log,
            (cmd, reason, log[-4000:]),
        )
        return log

    def prepare(name, config):
        (work / "pre").write_text(config.replace("unused", name))
        invoke(2, args.preprocess, "--config", "pre")

    def run(n, text, check_only=False, reason=None, failure=False):
        (work / "run").write_text(text)
        before = set(work.iterdir())
        log = invoke(
            n,
            args.hooks if failure else args.solver,
            "--check-config" if check_only else "--config",
            "run",
            reason=reason,
            failure=failure,
        )
        if check_only and not reason:
            check(before == set(work.iterdir()) and "CONFIG_OK" in log, log)
        return log

    def reference(case, groups, steps):
        (work / "groups").write_text(groups)
        log = invoke(1, args.sampler, case, "groups", steps, "package", 0)
        return {
            (r[1], int(r[3])): int(r[5])
            for r in map(str.split, log.splitlines())
            if r[:1] == ["FRAME"]
        }

    def config(case, folder, steps):
        return (
            f"package.directory = {case}\nfluid.kinematic_viscosity = 0.01\nrun.max_steps = {steps}\nfwh.output_directory = {folder}\n"
            + REFERENCE
        )

    peak = 2 if args.light else 4
    example = ROOT / "Examples/FWH"
    prepare("package-fwh", (example / "preprocess.inputs").read_text())
    demo = (example / "run.inputs").read_text()
    check(
        "parts=2 parts_without_checkpoint=1" in run(peak, demo, True), "volume estimate"
    )
    demo_log = run(peak, demo)
    for line in demo_log.splitlines():
        if line.startswith(("FWH_CHECKPOINT ", "LBM_CHECKPOINT ", "FWH_GROUP ")):
            print(line, flush=True)
    folder = work / "sound-01"
    check(not list(folder.rglob("*.partial")), "unpublished data")
    verify(folder, work / "package-fwh", "wake")
    series = Series(folder, "wake")
    check(series.parts == 2 and series.rows == 3584 and series.count == 9, "demo")
    for step, time, near in series.frames("near"):
        check(
            100 <= step <= 108
            and time == step / 4
            and near.shape == (1536, 4)
            and np.allclose(near, [1, 0.02, 0, 0], rtol=0, atol=1e-8),
            step,
        )
    for part, start in enumerate([100, 105]):
        with h5py.File(series.path / f"samples_{part:06d}.h5") as f:
            check(
                list(f["level_step"][:])
                == list(range(start, 105 if part == 0 else 109)),
                "checkpoint split",
            )
    print("PASS wake 100..104 105..108", flush=True)
    run(1, demo, True, "new directory")
    run(1, demo.replace("sound-01", "state_25"), True, "conflicts with checkpoint")
    run(1, demo.replace("sound-01", "package-fwh/data"), True, "outside the package")
    run(
        1,
        config("package-fwh", "bad", 1).replace(REFERENCE, "") + group("x", "near", 1),
        True,
        "reference_density",
    )
    check(not (work / "bad").exists(), "failed preflight published")

    solid = fixed(work).replace(
        "package.directory = package", "package.directory = unused"
    )
    solid = solid.replace(
        "x_min.type = periodic", "x_min.type = velocity_inlet"
    ).replace("x_max.type = periodic", "x_max.type = density_outlet")
    solid += "boundary.reference_density = 1\nsponge.x_min.thickness_cells = 1\n"
    prepare("solid", solid + surface("ball", "sphere", center="8 8 8", radius=4.9))
    text = config("solid", "open", 1).replace(REFERENCE, "") + group(
        "wall", "ball", 1, start_step=0
    )
    log = run(2, text.replace("frames_per_file = 64", "frames_per_file = 1"))
    check(Series(work / "open", "wall").parts == 3, "one frame per volume")
    check("reference_source=boundary" in log, "boundary reference")
    check(len(verify(work / "open", work / "solid", "wall")[1]) == 3, "wall")
    print("PASS open boundary with EB2 and sponge", flush=True)

    # Three coincident copies retain independent surface IDs. Vary batch and volume independently.
    base = (
        (ROOT / "Examples/TGV3D/preprocess.inputs")
        .read_text()
        .replace("= package", "= unused")
        .replace("64 64 64", "32 32 32")
        .replace("= 32\ngrid.blocking", "= 16\ngrid.blocking")
    )
    names = []
    for prefix in ("a", "b", "c"):
        base += matrix().replace("surface.", "surface." + prefix)
        names.extend(
            prefix + label + suffix
            for label in ["tube", "oval", "sphere", "box"]
            for suffix in ["_half", ""]
        )
    prepare("mixed", base)
    groups = group("mix", " ".join(names), 1, start_step=0)
    expected = reference("mixed", groups, 4)
    baseline = None
    trials = [(1, 64, 3), (2, 1, 2), (peak, 64, 5)]
    if not args.light:
        trials.append((4, 1, 3))
    for n, buffer, limit in trials:
        name = f"m{n}_{buffer}"
        text = config("mixed", name, 4) + groups.replace(
            "batch_frames = 8", f"batch_frames = {buffer}"
        ).replace("frames_per_file = 64", f"frames_per_file = {limit}")
        log = run(n, text)
        summary = next(
            line for line in log.splitlines() if line.startswith("FWH_GROUP ")
        )
        check(f"batch={buffer} " in summary, summary)
        fields = dict(item.split("=", 1) for item in summary.split()[1:])
        expected_rows = int(fields["peak_rows"]) * min(buffer, limit)
        check(
            int(fields["buffer_rows"]) == expected_rows
            and f"max_bytes={32 * expected_rows} " in log,
            summary,
        )
        actual = verify(work / name, work / "mixed", "mix")
        if baseline is None:
            baseline = actual
        check(
            actual == baseline
            and actual[2] == expected
            and len(set(actual[1].values())) > 1,
            name,
        )
        check(Series(work / name, "mix").parts == (5 + limit - 1) // limit, name)
        print("PASS", name, summary, flush=True)

    hierarchy, groups, steps = nested(4)
    prepare("levels", hierarchy)
    expected = reference("levels", groups, 2)
    for n in (1, 2) if args.light else (1, 2, 4):
        name = f"h{n}"
        run(
            n,
            config("levels", name, 2)
            + groups.replace("frames_per_file = 64", "frames_per_file = 2"),
        )
        actual = {}
        for g in manifest(work / name)["group_names"].split():
            actual.update(verify(work / name, work / "levels", g)[2])
        check(
            actual == expected
            and sorted(actual) == sorted((g, s) for g, _, s in steps),
            name,
        )
        print("PASS four levels", n, flush=True)

    sparse = BASE + "grid.max_block_size_cells = 16\ngrid.blocking_factors = 8 8 8\n"
    prepare(
        "sparse",
        sparse
        + surface("patch", "sphere", center="12.3 8.1 8.3", radius=3.6)
        + surface("later", "sphere", center="12.3 8.1 8.3", radius=3.6),
    )
    groups = group("short", "patch", 1, start_step=0, end_step=1) + group(
        "empty", "later", 5
    )
    text = config("sparse", "tiny", 2) + groups
    log = run(peak, text)
    check(f"empty={peak - 1} " in log and "empty_modes=" in log, log)
    check(len(verify(work / "tiny", work / "sparse", "short")[1]) == 2, "tail")
    check(
        not verify(work / "tiny", work / "sparse", "empty")[1]
        and not list((work / "tiny/empty").glob("samples*")),
        "empty",
    )
    print("PASS empty ranks and zero frames", flush=True)
    if args.hooks:
        run(
            peak, text.replace("tiny", "fault"), reason="collective write", failure=True
        )
        directory = work / "fault"
        check(
            not (directory / "Complete").exists()
            and not list(directory.rglob("samples_*.h5"))
            and list(directory.rglob("*.h5.partial")),
            "failed transaction",
        )
        print("PASS rank-local failure unpublished", flush=True)
    for key in ("time", "layout_id", "surfel_id", "Complete"):
        bad = work / "corrupt"
        shutil.copytree(folder, bad)
        if key == "Complete":
            (bad / key).unlink()
        elif key == "surfel_id":
            with h5py.File(bad / "wake/geometry.h5", "r+") as file:
                data = file["surfaces/near/surfel_id"]
                data[0] = data[1]
        else:
            with h5py.File(bad / "wake/samples_000001.h5", "r+") as file:
                if key == "time":
                    file[key][0] += 1
                else:
                    file.attrs.modify(key, b"wrong")
        try:
            list(Series(bad, "wake").frames())
        except (ValueError, OSError):
            pass
        else:
            raise AssertionError(key)
        shutil.rmtree(bad)
    print("PASS invalid output rejected", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for key in ("preprocess", "solver", "sampler"):
        parser.add_argument(key, type=Path)
    parser.add_argument("--light", action="store_true")
    parser.add_argument("--hooks", type=Path)
    parser.add_argument("--mpiexec", default="mpirun")
    parser.add_argument("--gpus", default="0,1,2,3")
    options = parser.parse_args()
    for key in ("preprocess", "solver", "sampler", "hooks"):
        if getattr(options, key):
            setattr(options, key, getattr(options, key).resolve(strict=True))
    with TemporaryDirectory(prefix="fwh4-") as folder:
        exercise(options, Path(folder))
