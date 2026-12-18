"""Pair wall integrals with momentum by the actual end step."""

import subprocess
import sys
import numpy as np
from channel_production import fields, sampled_state


def audit(lines, h, log=None):
    domain = (12, 2, 3) if h == 35 else (6, 2, 3)
    previous = None
    frame = None
    initial = None
    impulse = np.zeros(2)
    worst = 0
    end = None
    j = 0
    for line in lines:
        if log:
            log.write(line)
        tag = line.partition(" ")[0]
        if tag == "LBM_METRICS":
            sampled_state(fields(line), h, domain=domain)
        elif tag == "PLANAR_PROFILE":
            r = fields(line)
            if j != int(r["j"]):
                raise ValueError("plane order")
            if j == 0:
                if frame is not None:
                    raise ValueError("missing wall interval")
                momentum = np.zeros(2)
                step = int(r["step"])
            if step != int(r["step"]):
                raise ValueError("mixed frame")
            momentum += [float(r["rho_u"]), float(r["rho_w"])]
            j += 1
            if j == 2 * h:
                j = 0
                if initial is None:
                    start = previous = step
                    initial = momentum.copy()
                else:
                    frame = step
        elif tag == "PLANAR_WALL_ACTUAL":
            r = fields(line)
            a, b = int(r["begin"]), int(r["end"])
            if a != previous or b != frame or b <= a:
                raise ValueError((a, b, previous, frame))
            impulse += (b - a) * np.array(
                [
                    sum(float(r[s + "_" + k]) for s in ("low", "high"))
                    for k in ("x", "z")
                ]
            )
            error = (momentum - initial + impulse) / ((b - start) * 3.2e-5) - [1, 0]
            if not np.isfinite(error).all() or abs(error).max() > 0.01:
                raise ValueError((b, error))
            worst = max(worst, abs(error).max())
            previous = b
            frame = None
        elif line.startswith("# completed step="):
            end = int(fields(line)["step"])
    if end is None or end != previous or frame is not None or j:
        raise ValueError("incomplete log")
    return worst


if __name__ == "__main__":
    name = sys.argv[2]
    with (
        open(name + ".log", "x") as log,
        subprocess.Popen(
            [sys.argv[1], "--config", name + ".inputs"],
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
        ) as proc,
    ):
        try:
            print(name, audit(proc.stdout, 35 if name.startswith("t") else 48, log))
            if proc.wait() != 0:
                raise RuntimeError(name)
        except BaseException:
            proc.terminate()
            raise
