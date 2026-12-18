"""Recompute signed W2.2 momentum balances and conditional jackknife bounds."""

import json
import os
from pathlib import Path
import runpy
import sys
from tempfile import TemporaryDirectory

import numpy as np


def compare(found, original):
    if isinstance(original, dict):
        assert found.keys() == original.keys()
        for key in original:
            compare(found[key], original[key])
    elif isinstance(original, list):
        for x, y in zip(found, original, strict=True):
            compare(x, y)
    else:
        np.testing.assert_allclose(found, original, rtol=0, atol=1e-12)


def check(source):
    data = source / "Benchmarks/ChannelWMLES"
    # The paired scripts extend the same Student t tables to 50 blocks.
    sys.path[:0] = [str(data / "paired_20261217"), str(data)]
    from assess import summarize

    with TemporaryDirectory() as tmp:
        for ref in ("v31", "v32"):
            (Path(tmp) / ref).symlink_to(source / "Release/LES/reference" / ref)
        work = Path(tmp) / "windows"
        work.mkdir()
        previous = Path.cwd()
        try:
            os.chdir(work)
            for name in ("h48", "long", "reverse"):
                if name == "h48":
                    h, first, end = 48, 110, 170
                    base = data / "long_20261217"
                    files = [data / "h48_20261217/formal"] + [
                        base / f"h{i}" for i in range(130, 171, 10)
                    ]
                else:
                    h, first, end = 35, 180, 280
                    base = data / "paired_20261217" / name
                    files = [data / "long_20261217" / name / "t190"] + [
                        base / f"t{i}" for i in range(200, 281, 10)
                    ]
                names = list(map(str, files))
                saved = json.loads((base / f"through{end}.json").read_text())
                current = summarize(names, h, first)
                assert not current["flags"] and current["cv_closure"] < 0.01
                for key in ("full", "windows", "blocks", "cv_closure"):
                    compare(current[key], saved[key])
                scripts = base if h == 48 else base.parent
                bounds = runpy.run_path(str(scripts / "jackknife.py"))["bounds"]
                jack = bounds(names, h)
                compare(
                    jack,
                    json.loads((base / f"through{end}_jackknife.json").read_text()),
                )
                print(
                    name,
                    json.dumps(
                        dict(
                            current["full"],
                            blocks=len(current["blocks"]),
                            jackknife=len(jack) - 1,
                            cv_closure=current["cv_closure"],
                        )
                    ),
                    flush=True,
                )
        finally:
            os.chdir(previous)


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("enable assertions")
    check(Path(sys.argv[1]).resolve(strict=True))
