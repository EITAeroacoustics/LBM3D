"""Compare V1 time conversion and restart slicing with direct enumeration."""

from itertools import product
from math import ceil, floor, inf, nextafter


def main():
    count = 0
    for base_dt, level, interval, at in product(
        (0.1, 0.25, 1.0), range(4), (1, 2, 3, 5), range(1, 41)
    ):
        dt = base_dt / 2**level
        for direction in (-inf, at * dt, inf):
            lower = nextafter(at * dt, direction)
            upper = nextafter(
                (at + 10) * dt, (at + 10) * dt if direction == at * dt else direction
            )
            first = ceil(lower / dt)
            last = floor(upper / dt)
            first -= int((first - 1) * dt >= lower)
            first += int(first * dt < lower)
            last += int((last + 1) * dt <= upper)
            last -= int(last * dt > upper)
            correct = [s for s in range(60) if lower <= s * dt <= upper][::interval]
            assert list(range(first, last + 1, interval)) == correct
            for restart in range(0, 53, 2**level):
                k = max(0, (restart - first) // interval + 1)
                assert [s for s in correct if s > restart] == list(
                    range(first + k * interval, last + 1, interval)
                )
            count += 1
    print(count, "clock windows PASS")


if __name__ == "__main__":
    main()
