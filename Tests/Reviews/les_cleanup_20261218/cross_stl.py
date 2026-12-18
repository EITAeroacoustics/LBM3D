"""Cross-read fixed STL V23 packages with two installed LES versions."""

from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

import h5py

from Benchmarks.RefinedSphere3D.block_archive import digest
from Release.LES import check


def simulate(work, prefix, ranks, label):
    config = "package.directory = package\nfluid.kinematic_viscosity = 0.02\nrun.max_steps = 2\nloads.interval_steps = 1\n"
    config += "\nturbulence.model = smagorinsky\nturbulence.cs = 0.1\n"
    config += "log.metrics_interval_steps = 1\ncheckpoint.hdf5_driver = mpio\n"
    config += f"checkpoint.prefix = {label}\n"
    log = check.run(work, prefix / "bin/exaflow", config, ranks)
    rows = []
    for key, count in [
        ("LBM_COMPOSITE_METRICS", 2),
        ("LBM_IBM_FLUID_MASS", 2),
        ("LBM_IBM_LOAD", 2),
        ("LBM_IBM_MASS", 1),
    ]:
        found = [line for line in log.splitlines() if line.startswith(key + " ")]
        if len(found) != count:
            raise ValueError((key, found))
        rows.extend(found)
    checkpoint = work / f"{label}_2"
    if not (checkpoint / "Complete").is_file():
        raise ValueError(checkpoint)
    levels = []
    for level in range(4):
        with h5py.File(checkpoint / f"AA_{level}/State.h5") as data:
            # Writers may assign different file offsets to the same global block.
            aa = data["AA"]
            blocks = []
            for block, box, start, size, count, _ in data["Index"][:].reshape(-1, 6):
                pos, length = int(start), int(size)
                if pos % aa.dtype.itemsize or length % aa.dtype.itemsize:
                    raise ValueError(level)
                raw = aa[
                    pos // aa.dtype.itemsize : (pos + length) // aa.dtype.itemsize
                ].tobytes()
                if len(raw) != length:
                    raise ValueError("truncated block")
                blocks.append((block, box, count, raw))
            if not blocks or sum(len(b[3]) for b in blocks) != aa.nbytes:
                raise ValueError("missing level data")
            levels.append(blocks)
    return rows, levels


def reject_legacy(work, candidate):
    for schema in (2, 5):
        with h5py.File(work / "package/EB2/Blocks.h5", "r+") as data:
            # Keep the archive envelope valid to reach the schema check.
            row = data["Index"][:6]
            start, size = map(int, row[2:4])
            data["Records"][start] = schema
            row[4] = digest(data["Records"][start : start + size].tobytes())
            row[5] = digest(row[:5].tobytes())
            data["Index"][:6] = row
            identity = 0
            for checksum in data["Index"][5::6]:
                identity ^= int(checksum)
        header = work / "package/EB2/Identity"
        prefix, _ = header.read_text().rsplit(maxsplit=1)
        header.write_text(f"{prefix} {identity}\n")
        manifest = work / "package/Manifest"
        lines = manifest.read_text().splitlines()
        for i, line in enumerate(lines):
            if line.startswith("EB2/Identity "):
                value = digest(b"EB2/Identity" + header.read_bytes())
                lines[i] = f"EB2/Identity {value}"
        manifest.write_text("\n".join(lines) + "\n")
        result = subprocess.run(
            [candidate / "bin/exaflow", "--config", "run.inputs"],
            cwd=work,
            text=True,
            timeout=60,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
        )
        if not result.returncode or "unsupported EB block schema" not in result.stdout:
            raise RuntimeError(result.stdout[-1500:])
        print(f"rejected retired EB block marker {schema}")


def main(reference, candidate):
    for ranks, writer in enumerate([reference, candidate], 1):
        with tempfile.TemporaryDirectory() as tmp:
            work = Path(tmp) / "case"
            shutil.copytree(reference / "share/exaflow/NonconvexSTL", work)
            check.run(
                work,
                writer / "bin/exaflow_preprocess",
                (work / "preprocess.inputs").read_text(),
                3 - ranks,
            )
            expected = simulate(work, reference, ranks, "baseline")
            actual = simulate(work, candidate, ranks, "current")
            if actual[0] != expected[0]:
                raise ValueError((actual[0], expected[0]))
            if actual[1] != expected[1]:
                raise ValueError("AA mismatch")
            print(
                f"{writer.name} {3 - ranks}->{ranks} ranks: 4 AA levels, metrics, mass and loads identical"
            )
            if writer == candidate:
                reject_legacy(work, candidate)


if __name__ == "__main__":
    main(*(Path(arg).resolve(strict=True) for arg in sys.argv[1:]))
