"""Check channel lengths, periods and frequencies held out of outlet selection."""

import argparse
import itertools
import json
import multiprocessing

import linear
import numpy as np


def cases():
    # Scale the lattice viscosity with span, holding the reference Re fixed.
    for (length, period), speed, model in itertools.product(
        [(24, 128), (52, 160), (80, 128), (112, 160)],
        (0.05, 0.075, 0.1, 0.15),
        ("base", "outward", "unit", "mixed"),
    ):
        for a, b in (
            (0, 0),
            (1, 0),
            (1, 1),
            (2, 0),
            (2, 1),
            (3, 0),
            (3, 1),
            (4, 0),
            (5, 0),
            (period // 3, 3),
            (period // 2, round(period * 11 / 24)),
            (period // 2, period // 2),
        ):
            yield (length, speed, period, a, b, model)


def growth(row):
    matrix = linear.symbol(*row, nu=row[1] * 0.00006 * row[2] / 96)
    values = np.linalg.eigvals(matrix)
    root = values[np.abs(values).argmax()]
    return [
        *row,
        float(np.log(abs(root))),
        float(abs(np.angle(root))),
        int((abs(values) > 1 + 1e-10).sum()),
    ]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=1)
    with multiprocessing.Pool(parser.parse_args().workers) as pool:
        for answer in pool.imap_unordered(growth, cases()):
            print(json.dumps(answer), flush=True)
