"""Two locally fixed cylindrical partitions with a common instantaneous overlap."""

from __future__ import annotations

import math
from dataclasses import dataclass
from fractions import Fraction
from typing import Iterator


@dataclass(frozen=True)
class Band:
    face: str
    count: int
    x: float  # relative to the common axis point C
    radius_low: float
    radius_high: float

    @property
    def area_per_radian(self) -> float:
        if self.face == "side":
            return self.radius_high  # unit axial strip
        return (
            (self.radius_high - self.radius_low)
            * (self.radius_high + self.radius_low)
            / 2
        )

    @property
    def width(self) -> float:
        return math.tau / self.count


@dataclass(frozen=True)
class Cylinder:
    # Both frames have the same axial grid origin and spacing. Indices are faces.
    cells: int = 32
    x_low: int = 10
    x_high: int = 22
    radius: float = 6.25
    rings: int = 6
    sectors_at_center: int = 4

    def __post_init__(self):
        indices = (
            self.cells,
            self.x_low,
            self.x_high,
            self.rings,
            self.sectors_at_center,
        )
        if not all(type(i) is int for i in indices):
            raise ValueError("Expected integer grid and face indices and sector counts")
        if (
            not 0 < self.x_low < self.x_high < self.cells
            or not 0 < self.radius < self.cells / 2
        ):
            raise ValueError(
                "Both common end planes and the complete rim must be interior"
            )
        if self.rings < 1 or self.sectors_at_center < 4 or self.sectors_at_center % 4:
            raise ValueError("Use at least one ring and fourfold angular symmetry")

    @property
    def length(self):
        return self.x_high - self.x_low

    @property
    def center(self):
        return ((self.x_high + self.x_low) / 2, self.cells / 2, self.cells / 2)

    @property
    def rim_count(self):
        return self.sectors_at_center * (2 * self.rings - 1)

    def bands(self) -> Iterator[Band]:
        for i in range(self.x_low, self.x_high):
            yield Band(
                "side",
                self.rim_count,
                i + 0.5 - self.center[0],
                self.radius,
                self.radius,
            )
        for face, sign in (("low", -1), ("high", 1)):
            for j in range(1, self.rings + 1):
                yield Band(
                    face,
                    self.sectors_at_center * (2 * j - 1),
                    sign * self.length / 2,
                    self.radius * (j - 1) / self.rings,
                    self.radius * j / self.rings,
                )


@dataclass(frozen=True)
class Overlap:
    inner: int
    outer: int
    start: float  # unwrapped inertial angle
    width: float
    fraction: float  # identical normalization in either direction


def overlaps(count: int, turns: Fraction) -> Iterator[Overlap]:
    """Use the same positive subarcs for both rows and columns of this band."""
    shift, residual = divmod((turns % 1) * count, 1)
    pitch = math.tau / count
    for inner in range(count):
        outer = (inner + shift) % count
        yield Overlap(
            inner,
            outer,
            (outer + float(residual)) * pitch,
            float(1 - residual) * pitch,
            float(1 - residual),
        )
        if residual:
            yield Overlap(
                inner,
                (outer + 1) % count,
                (outer + 1) * pitch,
                float(residual) * pitch,
                float(residual),
            )


def transfer(values, pieces: list[Overlap], *, to_inner=False):
    """Area averages of a piecewise constant field using A or its transpose."""
    result = [0.0] * len(values)
    for piece in pieces:
        source, target = piece.inner, piece.outer
        if to_inner:
            source, target = target, source
        result[target] += piece.fraction * values[source]
    return result


def mapping_metrics(cylinder: Cylinder, turns: Fraction) -> dict:
    # An aligned row may have only one entry. Never drop a small positive arc.
    result = {}
    for count in sorted({band.count for band in cylinder.bands()}):
        pieces = list(overlaps(count, turns))
        constant = [1.0] * count
        if any(piece.width <= 0 or piece.fraction <= 0 for piece in pieces):
            raise ArithmeticError("A positive overlap cannot be represented in FP64")
        metrics = {
            "subarcs": len(pieces),
            "min_fraction": min(p.fraction for p in pieces),
            "row_sum_error": max(abs(v - 1) for v in transfer(constant, pieces)),
            "column_sum_error": max(
                abs(v - 1) for v in transfer(constant, pieces, to_inner=True)
            ),
            "modes": {},
        }
        # A mode exp(i*m*theta) in local coordinates acquires exp(-i*m*phi)
        # in the outer coordinates. Skip Nyquist and aliased harmonics.
        for mode in (1, 2, 4):
            if 2 * mode >= count:
                continue
            initial = [
                complex(math.cos(angle), math.sin(angle))
                for angle in (math.tau * mode * i / count for i in range(count))
            ]
            mapped = transfer(initial, pieces)
            ideal_phase = -math.tau * mode * float(turns % 1)
            gain = (
                sum(
                    value * original.conjugate()
                    for value, original in zip(mapped, initial)
                )
                / count
            )
            ratio = gain * complex(math.cos(ideal_phase), -math.sin(ideal_phase))
            metrics["modes"][str(mode)] = {
                "gain": abs(ratio),
                "phase_error_rad": math.atan2(ratio.imag, ratio.real),
            }
        result[str(count)] = metrics
    return result
