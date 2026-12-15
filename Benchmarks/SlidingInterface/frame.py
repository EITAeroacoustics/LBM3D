"""FP64 pointwise F01 reference, in lattice units, without streaming or AA slots."""

import math

# Physical q order from Source/Model/D3Q19.H. The rotation axis is x.
DIRECTIONS = (
    (0, 0, 0),
    (1, 0, 0),
    (-1, 0, 0),
    (0, 1, 0),
    (0, -1, 0),
    (0, 0, 1),
    (0, 0, -1),
    (1, 1, 0),
    (-1, -1, 0),
    (1, -1, 0),
    (-1, 1, 0),
    (1, 0, 1),
    (-1, 0, -1),
    (1, 0, -1),
    (-1, 0, 1),
    (0, 1, 1),
    (0, -1, -1),
    (0, 1, -1),
    (0, -1, 1),
)
WEIGHTS = (1 / 3,) + (1 / 18,) * 6 + (1 / 36,) * 12
SECOND_COMPONENTS = ((0, 0), (1, 1), (2, 2), (0, 1), (0, 2), (1, 2))


def relative(velocity, position, phase, omega) -> tuple[float, float, float]:
    """Return Q^T u - W s at a point s in the rotating frame."""
    ux, uy, uz = velocity
    _, sy, sz = position
    cosine, sine = math.cos(phase), math.sin(phase)
    vy = cosine * uy + sine * uz + omega * sz
    vz = cosine * uz - sine * uy - omega * sy
    return ux, vy, vz


def absolute(velocity, position, phase, omega) -> tuple[float, float, float]:
    """Return Q (v + W s), using the same local point s as relative()."""
    vx, vy, vz = velocity
    _, sy, sz = position
    vy -= omega * sz
    vz += omega * sy
    cosine, sine = math.cos(phase), math.sin(phase)
    return vx, cosine * vy - sine * vz, sine * vy + cosine * vz


def _dot(left, right):
    return left[0] * right[0] + left[1] * right[1] + left[2] * right[2]


def equilibrium(rho, velocity) -> tuple[float, ...]:
    """Third-order D3Q19 equilibrium, in physical population units."""
    speed_squared = _dot(velocity, velocity)
    populations = []
    for weight, direction in zip(WEIGHTS, DIRECTIONS):
        cu = _dot(direction, velocity)
        populations.append(
            weight
            * rho
            * (
                1.0
                + 3.0 * cu
                + 4.5 * cu * cu
                + 4.5 * cu * cu * cu
                - 1.5 * speed_squared
                - 4.5 * speed_squared * cu
            )
        )
    return tuple(populations)


def _impulse(rho, velocity, position, omega):
    # Coriolis and centrifugal impulses. The lattice time step is already one.
    _, vy, vz = velocity
    _, sy, sz = position
    return (
        0.0,
        rho * (2.0 * omega * vz + omega * omega * sy),
        rho * (-2.0 * omega * vy + omega * omega * sz),
    )


def _guo(velocity, impulse):
    """Guo source G before the collision factor 1 - 1/(2 tau)."""
    uf = _dot(velocity, impulse)
    source = []
    for weight, direction in zip(WEIGHTS, DIRECTIONS):
        cu = _dot(direction, velocity)
        cf = _dot(direction, impulse)
        source.append(weight * (3.0 * (cf - uf) + 9.0 * cu * cf))
    return tuple(source)


def _momentum(populations):
    if len(populations) != len(DIRECTIONS):
        raise ValueError("Expected 19 physical populations")
    return tuple(
        math.fsum(f * c[i] for f, c in zip(populations, DIRECTIONS)) for i in range(3)
    )


def _second(populations):
    if len(populations) != len(DIRECTIONS):
        raise ValueError("Expected 19 physical populations")
    return tuple(
        math.fsum(f * c[i] * c[j] for f, c in zip(populations, DIRECTIONS))
        for i, j in SECOND_COMPONENTS
    )


def _recover(rho, momentum, position, omega, *, post):
    # (I +/- W) v = m/rho -/+ W^2 s/2. Both reads refer to the same instant.
    if rho <= 0 or not math.isfinite(rho):
        raise ValueError("rotating population density must be finite and positive")
    sign = -1.0 if post else 1.0
    correction = 0.5 * sign * omega * omega
    rhs_y = momentum[1] / rho + correction * position[1]
    rhs_z = momentum[2] / rho + correction * position[2]
    return (
        momentum[0] / rho,
        (rhs_y + sign * omega * rhs_z) / (1.0 + omega * omega),
        (rhs_z - sign * omega * rhs_y) / (1.0 + omega * omega),
    )


def _error(actual, expected):
    actual, expected = tuple(actual), tuple(expected)
    if len(actual) != len(expected):
        raise ValueError("Incompatible moment dimensions")
    return max(abs(a - b) for a, b in zip(actual, expected))


def audit_collision(velocity, position, phase, omega, viscosity) -> dict[str, float]:
    """Initialize a uniform inertial flow at unit density and collide one point."""
    tau = 0.5 + 3.0 * viscosity
    parameters = (*velocity, *position, phase, omega, tau)
    if tau <= 0.5 or not all(map(math.isfinite, parameters)):
        raise ValueError("F01 requires finite data and a relaxation time above 0.5")
    local = relative(velocity, position, phase, omega)
    initial_impulse = _impulse(1.0, local, position, omega)
    initial_eq = equilibrium(1.0, local)
    initial_source = _guo(local, initial_impulse)
    incoming = tuple(f - 0.5 * g for f, g in zip(initial_eq, initial_source))

    # Reconstruct from f^- alone to exercise the velocity-dependent force solve.
    rho = math.fsum(incoming)
    before = _momentum(incoming)
    recovered = _recover(rho, before, position, omega, post=False)
    impulse = _impulse(rho, recovered, position, omega)
    source = _guo(recovered, impulse)
    eq = equilibrium(rho, recovered)
    outgoing = tuple(
        f - (f - target) / tau + (1.0 - 0.5 / tau) * g
        for f, target, g in zip(incoming, eq, source)
    )
    post_rho = math.fsum(outgoing)
    after = _momentum(outgoing)
    post_velocity = _recover(post_rho, after, position, omega, post=True)

    # For a uniform inertial field b=Q^T U, the material derivative is
    # -W b - W v. This independent form checks the centrifugal sign.
    _, uy, uz = velocity
    by = math.cos(phase) * uy + math.sin(phase) * uz
    bz = math.cos(phase) * uz - math.sin(phase) * uy
    acceleration = (0.0, omega * (bz + local[2]), -omega * (by + local[1]))
    source_second = tuple(
        recovered[i] * impulse[j] + impulse[i] * recovered[j]
        for i, j in SECOND_COMPONENTS
    )
    equilibrium_second = tuple(
        rho * (recovered[i] * recovered[j] + (1.0 / 3.0 if i == j else 0.0))
        for i, j in SECOND_COMPONENTS
    )

    # Preserve both residuals. At tau=1 the post-collision residual alone
    # contains no information about the pre-collision stress.
    pre_residual = tuple(
        f - target + 0.5 * g for f, target, g in zip(incoming, eq, source)
    )
    post_residual = tuple(
        f - target - 0.5 * g for f, target, g in zip(outgoing, eq, source)
    )
    pre_stress, post_stress = _second(pre_residual), _second(post_residual)
    metrics = {
        "min_pre_population": min(incoming),
        "min_post_population": min(outgoing),
        "min_equilibrium": min(eq),
        "density_error": max(abs(rho - 1.0), abs(post_rho - 1.0)),
        "mass_error": abs(post_rho - rho),
        "pre_velocity_error": _error(recovered, local),
        "post_velocity_error": _error(post_velocity, local),
        "absolute_velocity_error": _error(
            absolute(post_velocity, position, phase, omega), velocity
        ),
        "acceleration_error": _error(initial_impulse, acceleration),
        "impulse_error": _error((a - b for a, b in zip(after, before)), impulse),
        "source_mass_error": abs(math.fsum(source)),
        "source_momentum_error": _error(_momentum(source), impulse),
        "source_second_error": _error(_second(source), source_second),
        "equilibrium_second_error": _error(_second(eq), equilibrium_second),
        "pre_equilibrium_error": max(map(abs, pre_residual)),
        "post_equilibrium_error": max(map(abs, post_residual)),
        "pre_stress_error": max(map(abs, pre_stress)),
        "post_stress_error": max(map(abs, post_stress)),
        "stress_relaxation_error": _error(
            post_stress, ((1.0 - 1.0 / tau) * value for value in pre_stress)
        ),
    }
    if not all(map(math.isfinite, metrics.values())):
        raise ArithmeticError("non-finite F01 collision metrics")
    return metrics
