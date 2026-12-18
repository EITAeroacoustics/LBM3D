import os
import sys
import subprocess
import tempfile
import math
import hashlib
from pathlib import Path
import h5py
import json


def digest(path):
    result = hashlib.sha256()
    with h5py.File(path / "AA_0/State.h5") as f:
        for name in ["Index", "AA"]:
            data = f[name]
            for i in range(0, len(data), 1048576):
                result.update(data[i : i + 1048576].tobytes())
    return result.hexdigest()


HERE = Path(__file__).resolve().parent


def main():
    binary, package = map(lambda x: Path(x).resolve(), sys.argv[1:])
    devices = os.environ["CUDA_VISIBLE_DEVICES"].split(",")
    if len(devices) != 2 or len(set(devices)) != 2:
        raise ValueError("Select two distinct GPUs")
    refs = json.loads((HERE / "ref.json").read_text())
    base = (HERE / "pilot.inputs").read_text()
    old = base.replace("wall.reflection = shifted_centered\n", "")
    results = {}
    with tempfile.TemporaryDirectory(dir=".") as tmp:
        folder = Path(tmp).resolve()
        (folder / "channel").symlink_to(package)

        def run(name, config, *, check=False, fail=None, ranks=1):
            path = folder / (name + ".inputs")
            path.write_text(config.replace("prefix = pilot", "prefix = " + name))
            flag = "--check-config" if check else "--config"
            args = [str(binary), flag, path.name]
            if ranks == 2:
                args = ["mpirun", "-np", "2", *args]
            proc = subprocess.run(
                args,
                cwd=folder,
                text=True,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                env={**os.environ, "CUDA_VISIBLE_DEVICES": ",".join(devices[:ranks])},
                timeout=60,
            )
            text = proc.stdout
            if (proc.returncode != 0) != (fail is not None) or (
                fail and fail not in text
            ):
                raise RuntimeError(name + " " + text[-1600:])
            if fail:
                if "LBM_RESTART path=" in text:
                    raise RuntimeError("Accepted incompatible archive")
                results[name] = fail
            elif check:
                if "reflection=shifted_centered_v1" not in text:
                    raise ValueError(text)
                results[name] = "preflight"
            else:
                step = int(config.split("run.max_steps = ")[1].splitlines()[0])
                cp = folder / f"{name}_{step}"
                if not (cp / "Complete").exists():
                    raise ValueError(name)
                results[name] = digest(cp)
            print(name, results[name], flush=True)
            return text

        run("preflight", base, check=True)
        run(
            "invalid",
            base.replace("shifted_centered", "shifted"),
            check=True,
            fail="wall.reflection requires",
        )
        run(
            "resolved",
            base.replace("wall.model = spalding", "wall.model = resolved"),
            check=True,
            fail="wall.reflection requires",
        )
        run(
            "curve",
            base.replace("wall.model = spalding", "wall.model = eb_spalding"),
            check=True,
            fail="wall.reflection requires",
        )
        run(
            "layer",
            base.replace("sample_layer = 4", "sample_layer = 36"),
            check=True,
            fail="paired y walls",
        )
        text = run("center", base, ranks=2)
        rows = [
            dict(item.split("=", 1) for item in line.split()[1:])
            for line in text.splitlines()
            if line.startswith("PLANAR_WALL_ACTUAL ")
        ]
        if [int(row["end"]) for row in rows] != list(range(1, 10)):
            raise ValueError("Missing wall steps")
        for key in ("max_abs_error", "max_abs_mass"):
            values = [float(row[key]) for row in rows]
            if not all(math.isfinite(x) and 0 <= x < 1e-8 for x in values):
                raise ValueError(key)
            results[key] = max(values)
        run("default", old, ranks=2)
        if results["center"] != refs["ref_9"] or results["default"] != refs["before_9"]:
            raise ValueError("Different AA payload")
        run(
            "wrong_center",
            base + "restart.path = default_9\n",
            check=True,
            fail="Incompatible or incomplete checkpoint",
        )
        run(
            "wrong_default",
            old + "restart.path = center_9\n",
            check=True,
            fail="Incompatible or incomplete checkpoint",
        )
        run(
            "resume",
            base.replace("max_steps = 9", "max_steps = 10")
            + "restart.path = center_9\n",
        )
        run("direct", base.replace("max_steps = 9", "max_steps = 10"))
        if results["resume"] != results["direct"]:
            raise ValueError("Different continuation")
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
