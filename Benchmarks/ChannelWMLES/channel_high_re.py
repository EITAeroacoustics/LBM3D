"""Lee & Moser high-Re fixed-drive channel. Use the actual wall impulses."""

import argparse
from dataclasses import replace
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

if __package__:
    from . import channel_production as prod
    from .channel_uncertainty import blocking
else:
    import channel_production as prod
    from channel_uncertainty import blocking

RE_TAU = 5185.897
BULK_PLUS = 125000 / RE_TAU
DNS = prod.Reference(RE_TAU, BULK_PLUS, 2 / BULK_PLUS**2, "lm")
HASHES = {
    "mean_prof.dat": "995320b059db668a5559e83057ae82d14a526d3253567bd8ffe097a0a1b99c96",
    "vel_fluc.dat": "bafc4ee4ec4c37e268ece0a81162f9fa2e934e980cd2710629bb42b8218ae227",
}


def reference(folder):
    data = []
    for name, digest in HASHES.items():
        path = folder / name
        if sha256(path.read_bytes()).hexdigest() != digest:
            raise ValueError(f"Unexpected Lee & Moser data: {name}")
        data.append(np.loadtxt(path, comments="%"))
    mean, stress = data
    if not np.array_equal(mean[:, 0], stress[:, 0]):
        raise ValueError("Mismatched DNS wall distances")
    # dU+/dy+ is already molecular shear in wall units.
    return list(
        map(tuple, np.column_stack((mean[:, [0, 2, 3]], stress[:, 2:8])).tolist())
    )


def check(logs, half, last_step, domain, *, dense_start=True):
    expected = 1
    extrema = []
    digests = {}
    for path in logs:
        if path.name in digests:
            raise ValueError("Duplicate log name")
        digest = sha256()
        with path.open("rb") as stream:
            for raw in stream:
                digest.update(raw)
                if not raw.startswith((b"LBM_RUN ", b"LBM_METRICS ")):
                    continue
                line = raw.decode()
                if line.startswith("LBM_RUN "):
                    row = prod.fields(line)
                    if (row["prob_lo"], row["prob_hi"], row["boundary"]) != (
                        "0,0,0",
                        ",".join(map(str, domain)),
                        "0,0,1,1,0,0",
                    ):
                        raise ValueError("Unexpected high-Re channel domain")
                elif line.startswith("LBM_METRICS "):
                    row = prod.fields(line)
                    if int(row["step"]) != expected:
                        raise ValueError(f"Expected channel metrics at step {expected}")
                    extrema.append(prod.sampled_state(row, half, domain=domain))
                    interval = 25 if dense_start and expected < 500 else 125
                    expected = interval if expected == 1 else expected + interval
        digests[path.name] = digest.hexdigest()
    if expected != last_step + 125:
        raise ValueError("Incomplete high-Re metrics")
    ma, minimum, rho = zip(*extrema)
    return digests, dict(
        samples=len(ma),
        max_ma=max(ma),
        min_f=min(minimum),
        max_mean_density_error=max(abs(r - 1) for r in rho),
    )


def study(folder, logs, half, end, domain=(6, 2, 3)):
    dns = replace(DNS, domain=domain)
    if half not in (25, 35) or end < 60 or end % 10:
        raise ValueError("Require H25 or H35 and at least six 10-time blocks")
    step = 250 * half
    table = reference(folder)
    digests, samples = check(logs, half, end * step, domain)
    # Average raw moments before deriving covariances in each window.
    layer, means, walls, ends = prod.reduce_runs(
        logs, 0, end * step, 125, end // 2, reference=dns
    )
    if (layer - 0.5) / half != 0.1 or means.shape[1] != 2 * half:
        raise ValueError("Wrong channel sampling height")

    def pool(x):
        return x.reshape(-1, 5, *x.shape[1:]).mean(axis=1)

    runs = prod.summarize(
        table, 0, end * step, 125, layer, pool(means), pool(walls), ends[::5], dns
    )
    tail = prod.summarize(
        table,
        (end - 10) * step,
        end * step,
        125,
        layer,
        means[-5:],
        walls[-5:],
        ends[-6:],
        dns,
    )
    tail["blocks"] = runs["windows"]
    tail["drift"] = prod.stress.drift(dict(tail, tail={"end": end * step}))
    full = tail["full"]
    tail["criteria"] = {
        "abs_bulk_error": [abs(full["bulk_error"]), 0.05],
        "abs_cf_error": [abs(full["cf_error"]), 0.1],
        "max_abs_balance": [max(abs(w["balance"]) for w in tail["windows"]), 0.01],
        "max_velocity_rms": [
            max(full[s]["velocity_rms"] for s in ("low", "high")),
            0.05,
        ],
        "max_lm_stress_rms": [
            max(full[s]["lm_stress_rms"] for s in ("low", "high")),
            0.1,
        ],
    }
    tail["outside_limits"] = [
        k for k, (value, limit) in tail["criteria"].items() if value > limit
    ]

    # Recompute RMS after pooling per-plane raw moments and the actual impulse.
    def measure(block):
        profile = block[:-4].reshape(2 * half, -1)
        bulk = profile[:, 0].mean()
        sides = [
            prod.stress.side(
                profile[:, :12], table, layer, sign, bulk_plus=BULK_PLUS, name="lm"
            )
            for sign in (1, -1)
        ]
        return dict(
            bulk_error=bulk / (BULK_PLUS * prod.stats.FRICTION) - 1,
            cf_error=(block[-4] + block[-3]) / bulk**2 / dns.cf - 1,
            low_rms=sides[0]["velocity_rms"],
            high_rms=sides[1]["velocity_rms"],
        )

    data = np.column_stack((means.reshape(len(means), -1), walls))
    tail["last_30"] = measure(data[-15:].mean(axis=0))
    tail["blocking"] = {
        str(2 * width): blocking(data[-15:], width, measure) for width in (1, 3, 5)
    }
    tail["samples"] = samples
    tail["reference"] = vars(dns)
    tail["log_sha256"] = digests
    return tail


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path)
    parser.add_argument("half", type=int)
    parser.add_argument("end", type=int)
    parser.add_argument("logs", type=Path, nargs="+")
    parser.add_argument(
        "--domain", choices=["6,2,3", "12,2,3", "6,2,6", "12,2,6"], default="6,2,3"
    )
    args = parser.parse_args()
    print(
        json.dumps(
            study(
                args.reference,
                args.logs,
                args.half,
                args.end,
                tuple(map(int, args.domain.split(","))),
            ),
            indent=2,
            allow_nan=False,
        )
    )
