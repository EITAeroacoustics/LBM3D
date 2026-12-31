"""Vary channel length, speed at fixed Re and transverse period."""

import argparse
import json
import multiprocessing

import linear


def cases(models=("base", "outward")):
    for length in (8, 16, 32, 64, 96):
        for speed in (0.025, 0.05, 0.075, 0.10, 0.125, 0.15):
            for ky, kz in (
                (0, 0),
                (1, 0),
                (1, 1),
                (2, 0),
                (2, 1),
                (4, 0),
                (64, 4),
                (96, 96),
                (96, 88),
                (61, 61),
            ):
                for model in models:
                    yield length, speed, 192, ky, kz, model


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument(
        "--models",
        nargs="+",
        choices=linear.MODELS + linear.CHOICES,
        default=("base", "outward"),
    )
    args = parser.parse_args()
    with multiprocessing.Pool(args.workers) as pool:
        for r in pool.imap_unordered(linear.growth, cases(args.models)):
            print(json.dumps(r), flush=True)
