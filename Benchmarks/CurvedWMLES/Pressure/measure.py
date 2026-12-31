"""Gate completed steps independently of the process return code."""

import json
import sys
from pathlib import Path

import numpy as np


def metrics(path, *, sponge=False):
    forced = False
    fields = []
    mass = []
    final = 0
    abort = ""
    with (path / "run.log").open() as stream:
        for line in stream:
            if line.startswith(("LBM_METRICS ", "LBM_COMPOSITE_EXTREMA ")):
                d = dict(s.split("=") for s in line.split()[1:])
                assert (
                    int(d["step"]) == len(fields) + 1
                    and int(d.get("nonfinite", 0)) == 0
                )
                fields.append([float(d[k]) for k in ["min_rho", "min_f", "max_ma"]])
            if line.startswith("LBM_OPEN_MASS "):
                d = dict(s.split("=") for s in line.split()[1:])
                assert int(d["begin"]) == len(mass) and int(d["end"]) == len(mass) + 1
                source = float(d["sponge"])
                assert np.isfinite(source)
                if sponge:
                    forced |= source != 0.0
                    m0, m1, inflow, outflow, replacement = [
                        float(d[k])
                        for k in (
                            "initial",
                            "final",
                            "incoming",
                            "outgoing",
                            "replacement",
                        )
                    ]
                    error = (m1 - m0) - (inflow - outflow) - replacement - source
                    assert (
                        min(m0, m1) > 0
                        and abs(error / m0 - float(d["relative_residual"])) < 1e-15
                    )
                else:
                    assert source == 0
                mass.append(float(d["relative_residual"]))
            if line.startswith("# completed step="):
                final = int(line.split()[2].split("=")[1])
            if "amrex::Abort" in line:
                abort = line.strip()
            if "AMReX" in line and "finalized" in line:
                assert final == len(fields) == len(mass) > 0
    assert fields and mass and np.isfinite(fields).all() and np.isfinite(mass).all()
    assert forced == sponge
    v = np.array(fields)
    a = np.abs(mass)
    peak = v[:, 2]
    return {
        "steps": len(v),
        "finished": final,
        "abort": abort,
        "rho": v[:, 0].min(),
        "f": v[:, 1].min(),
        "Ma": peak.max(),
        "above": int(sum(peak >= 0.3)),
        "at": int(peak.argmax()) + 1,
        "rel": a.max(),
        "fail": int(sum(a >= 1e-9)),
        "nrel": len(a),
    }


if __name__ == "__main__":
    for name in sys.argv[1:]:
        r = metrics(Path(name))
        print(name, json.dumps(r))
