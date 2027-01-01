"""Reference SI06 scales for archived grid studies."""

import math


def similarity(scale, steps, inflow, spin, radius, shape):
    return dict(
        case=6,
        steps=steps * scale**2,
        spin=spin / scale**2,
        coupled=1,
        cubic=1,
        signal=1,
        direct=0,
        radius=radius * scale,
        shape=shape,
        inflow=inflow / scale,
    )


def coefficients(diameter, inflow, spin, mean):
    radius, nu = diameter / 2, 1 / 6
    _, fx, fy, fz, torque = mean
    force_unit = (
        math.pi * radius**2 * inflow**2 / 2 if inflow else nu * abs(spin) * radius**2
    )
    return dict(
        Re_D=abs(inflow) * diameter / nu,
        Re_spin=abs(spin) * radius**2 / nu,
        force=[f / force_unit for f in (fx, fy, fz)],
        torque=-torque / (8 * math.pi * nu * spin * radius**3),
    )


if __name__ == "__main__":
    raise SystemExit(
        "SI driver retired. See Benchmarks/SlidingInterface/README.md for F."
    )
