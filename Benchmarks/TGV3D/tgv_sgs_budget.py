"""Compare directly sampled stress work with TGV energy decay."""

import argparse
import json
from math import isfinite, pi
from pathlib import Path

if __package__:
    from . import T07_dns_re1600 as dns
else:
    import T07_dns_re1600 as dns


def analyze(path, cells, model, reference):
    samples = []
    times = [row[0] for row in reference]
    dt = 2 * pi * dns.U0 / cells
    for line in path.read_text().splitlines():
        if not line.startswith("budget "):
            continue
        _, step, time, energy, molecular, sgs = line.split()
        time, energy, molecular, sgs = map(float, (time, energy, molecular, sgs))
        if (
            not all(map(isfinite, (time, energy, molecular, sgs)))
            or min(energy, molecular) <= 0
        ):
            raise ValueError(f"Invalid stress sample in {path}")
        if (
            int(step) != round((len(samples) + 1) * 0.5 / dt)
            or abs(time - int(step) * dt) > 1e-9
        ):
            raise ValueError(f"Unexpected sampling time in {path}")
        if (model == "laminar" and sgs != 0) or (model == "les" and sgs <= 0):
            raise ValueError(f"Unexpected SGS work in {path}")
        samples.append(
            dict(
                step=int(step),
                time=time,
                energy=energy,
                molecular=molecular,
                sgs=sgs,
                sgs_share=sgs / (molecular + sgs),
                dns_decay=dns.interpolate(reference, times, time, 2),
            )
        )
    if len(samples) != 20:
        raise ValueError(f"Incomplete TGV run in {path}")
    # Integrate in actual time. Do not force stress work to match energy loss.
    window = samples[9:]
    loss = window[0]["energy"] - window[-1]["energy"]
    work = {
        key: sum(
            0.5 * (a[key] + b[key]) * (b["time"] - a["time"])
            for a, b in zip(window, window[1:])
        )
        for key in ("molecular", "sgs")
    }
    return dict(
        samples=samples,
        interval_5_10=dict(loss=loss, **work, residual=loss - sum(work.values())),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("reference", type=Path)
    args = parser.parse_args()
    reference = dns.dns_table(args.reference)
    results = {
        str(n): {
            model: analyze(args.directory / f"budget{n}.{model}", n, model, reference)
            for model in ("laminar", "les")
        }
        for n in (128, 192)
    }
    print(json.dumps(results, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
