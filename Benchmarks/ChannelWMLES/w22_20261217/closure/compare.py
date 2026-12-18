"""Compare actual C candidate and installed V2 outputs without editing logs."""

import json
from hashlib import sha256
from pathlib import Path


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def compare(grid, model, prior, current):
    old = Path("../spectrumcheck") / str(grid)
    new = Path(str(grid))
    name = model + ".dense.log"
    for folder, record in ((old, prior), (new, current)):
        assert digest(folder / name) == record["dense_sha256"]
        assert digest(folder / (model + ".json")) == record["spectrum_sha256"]

    def metrics(folder):
        return [
            line
            for line in (folder / name).read_bytes().splitlines(keepends=True)
            if line.startswith(b"LBM_METRICS ")
        ]

    rows = metrics(new)
    assert rows == metrics(old) and len(rows) == current["scalars"]["steps"]

    def spectra(folder):
        return json.loads((folder / (model + ".json")).read_text())["spectra"]

    frames = spectra(new)
    assert frames == spectra(old) and set(frames) == {"0", "5", "9", "10"}
    for key in (
        "mach",
        "phase_error",
        "minimum_population",
        "minimum_density",
        "mass_drift",
        "errors",
    ):
        assert prior[key] == current[key]
    return dict(
        count=len(rows),
        metrics_sha256=sha256(b"".join(rows)).hexdigest(),
        frames=len(frames),
        passed=current["scalars"]["passed"],
        peak_time_error=current["scalars"]["dissipation_peak_time_error"],
        max_shell_l1=max(row["l1"] for row in current["errors"].values()),
    )


if __name__ == "__main__":
    prior = json.loads(
        Path(
            "../w21c/src/Benchmarks/ChannelWMLES/release_spectrum_20261216/results.json"
        ).read_text()
    )
    current = json.loads(Path("results.json").read_text())
    assert prior["solver"] == digest(Path("../physicslog/unpack/exaflow/bin/exaflow"))
    assert current["solver"] == digest(Path("bin/exaflow"))
    for key in ("preprocess", "reference", "dns"):
        assert prior[key] == current[key]
    result = {}
    for n in ("128", "192", "256"):
        for model in ("laminar", "smagorinsky"):
            result[n + model] = compare(
                n,
                model,
                prior["grids"][n]["runs"][model],
                current["grids"][n]["runs"][model],
            )
    Path("comparison.json").write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n"
    )
