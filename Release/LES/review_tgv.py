"""Verify the six archived C trajectories including the 128³ resolution limit."""

import gzip
from hashlib import sha256
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
CLOSURE = ROOT.parents[1] / "Benchmarks/ChannelWMLES/w22_20261217/closure"


def verify(content, digest, key):
    if sha256(content).hexdigest() != digest:
        raise ValueError(f"Changed TGV archive: {key}")


def main():
    runs = json.loads((CLOSURE / "results.json").read_text())["grids"]
    checks = json.loads((CLOSURE / "comparison.json").read_text())
    count = 0
    for grid in ("128", "192", "256"):
        base = ROOT / "reference/tgv" / grid
        cfg = base if grid == "128" else ROOT / "inputs/tgv" / grid
        verify((cfg / "pre.inputs").read_bytes(), runs[grid]["pre_input_sha256"], grid)
        for model in ("laminar", "smagorinsky"):
            key = grid + model
            record = runs[grid]["runs"][model]
            summary = checks[key]
            verify((cfg / f"{model}.inputs").read_bytes(), record["input_sha256"], key)
            dense = gzip.decompress((base / f"{model}.dense.log.gz").read_bytes())
            verify(dense, record["dense_sha256"], key)
            metrics = [
                line
                for line in dense.splitlines(True)
                if line.startswith(b"LBM_METRICS ")
            ]
            verify(b"".join(metrics), summary["metrics_sha256"], key)
            spectrum = (base / f"{model}.json").read_bytes()
            verify(spectrum, record["spectrum_sha256"], key)
            if (
                len(metrics) != summary["count"]
                or set(json.loads(spectrum)["spectra"]) != {"0", "5", "9", "10"}
                or summary["passed"] != (key != "128smagorinsky")
            ):
                raise ValueError(key)
            count += len(metrics)
    if count != 45838:
        raise ValueError(count)
    print(f"C archive verified, {count} time steps, 24 spectra")


if __name__ == "__main__":
    main()
