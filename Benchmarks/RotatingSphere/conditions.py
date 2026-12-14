"""Dimensionless rotating-sphere fixtures. No production package options."""

from __future__ import annotations

import math


def lattice_case(
    diameter: int, nu: float, angular_speed: float, inflow: float = 0.0
) -> dict:
    """All inputs in finest lattice units, rotation about the streamwise axis."""
    if type(diameter) is not int or diameter < 2:
        raise ValueError("diameter must contain at least two lattice cells")
    if (
        not all(map(math.isfinite, (nu, angular_speed, inflow)))
        or nu <= 0
        or inflow < 0
    ):
        raise ValueError(
            "require finite parameters, positive viscosity and nonnegative inflow"
        )
    wall_speed = angular_speed * diameter / 2
    mach = math.sqrt(3) * math.hypot(wall_speed, inflow)
    if mach >= 0.3:
        raise ValueError("estimated relative Mach number exceeds low-Mach range")
    return dict(
        diameter=diameter,
        nu=nu,
        angular_speed=angular_speed,
        inflow=inflow,
        tau=0.5 + 3 * nu,
        wall_speed=wall_speed,
        mach=mach,
        reynolds=inflow * diameter / nu,
        rotation_reynolds=abs(wall_speed) * diameter / (2 * nu),
        spin_ratio=wall_speed / inflow if inflow else None,
        steps_per_turn=math.tau / abs(angular_speed) if angular_speed else None,
        stokes_torque_unit_density=-8
        * math.pi
        * nu
        * (diameter / 2) ** 3
        * angular_speed
        if not inflow
        else None,
    )
