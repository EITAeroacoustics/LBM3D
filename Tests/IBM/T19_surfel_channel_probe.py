"""Exploratory planar-channel accuracy probe for the Surfel scattering candidate.

Requires NumPy. This is not an IBM acceptance test: it reports the observed
velocity error before the candidate boundary formula is frozen or ported to GPU.
Run with: python3 Tests/IBM/T19_surfel_channel_probe.py
"""

import numpy as np

CX = np.array([0, 1, -1, 0, 0, 0, 0, 1, -1, 1, -1, 1, -1, 1, -1, 0, 0, 0, 0])
CY = np.array([0, 0, 0, 1, -1, 0, 0, 1, -1, -1, 1, 0, 0, 0, 0, 1, -1, 1, -1])
OPPOSITE = np.array([0, 2, 1, 4, 3, 6, 5, 8, 7, 10, 9, 12, 11, 14, 13, 16, 15, 18, 17])
WEIGHT = np.array([12, 2, 2, 2, 2, 2, 2, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1]) / 36.0


def channel_error(
    cells: int, wall_offset: float, correction: str
) -> tuple[float, float, float, float]:
    viscosity = 0.1
    tau = 0.5 + 3.0 * viscosity
    length = cells - 2.0 * wall_offset
    force = 8.0 * viscosity * 0.02 / length**2
    steps = int(6.0 * length**2 / viscosity)

    fluid_volume = np.ones(cells)
    fluid_volume[0] = fluid_volume[-1] = 1.0 - wall_offset
    left_overlap = np.zeros(cells)
    left_overlap[:2] = [1.0 - wall_offset, wall_offset]
    right_overlap = left_overlap[::-1].copy()
    x = np.arange(cells, dtype=float) + 0.5
    x[0] = (wall_offset + 1.0) / 2.0
    x[-1] = (2.0 * cells - 1.0 - wall_offset) / 2.0

    left_distance = x[:2] - wall_offset
    right_distance = cells - wall_offset - x[-2:]
    left_gradient_weight = (
        fluid_volume[:2] * left_distance / np.dot(fluid_volume[:2], left_distance**2)
    )
    right_gradient_weight = (
        fluid_volume[-2:]
        * right_distance
        / np.dot(fluid_volume[-2:], right_distance**2)
    )
    overlap_distance = np.array([(1.0 - wall_offset) / 2.0, 1.0 - wall_offset / 2.0])
    centered_distance = overlap_distance - np.dot(left_overlap[:2], overlap_distance)

    populations = np.tile(WEIGHT, (cells, 1))
    for _ in range(steps):
        density = populations.sum(axis=1)
        velocity = (populations @ CY + 0.5 * force) / density
        cu = velocity[:, None] * CY[None, :]
        equilibrium = (
            density[:, None]
            * WEIGHT[None, :]
            * (1.0 + 3.0 * cu + 4.5 * cu**2 - 1.5 * velocity[:, None] ** 2)
        )
        source = (
            (1.0 - 0.5 / tau)
            * WEIGHT[None, :]
            * (
                3.0 * force * (CY[None, :] - velocity[:, None])
                + 9.0 * cu * CY[None, :] * force
            )
        )
        post_collision = populations - (populations - equilibrium) / tau + source
        next_populations = np.zeros_like(populations)
        left_gradient = np.dot(left_gradient_weight, velocity[:2])
        right_gradient = np.dot(right_gradient_weight, velocity[-2:])

        for q in range(19):
            if CX[q] == 0:
                next_populations[:, q] += post_collision[:, q]
            elif CX[q] == 1:
                direct_volume = fluid_volume - right_overlap
                next_populations[1:, q] += (
                    direct_volume[:-1] * post_collision[:-1, q] / fluid_volume[1:]
                )
                reflected = np.dot(right_overlap, post_collision[:, q])
                next_populations[-2:, OPPOSITE[q]] += (
                    right_overlap[-2:] * reflected / fluid_volume[-2:]
                )
                if correction == "gradient":
                    slope = 3.0 * WEIGHT[OPPOSITE[q]] * CY[OPPOSITE[q]] * right_gradient
                    next_populations[-2:, OPPOSITE[q]] += (
                        right_overlap[-2:]
                        * slope
                        * centered_distance[::-1]
                        / fluid_volume[-2:]
                    )
                elif correction == "local_velocity":
                    mean_velocity = (
                        np.dot(right_overlap, velocity) / right_overlap.sum()
                    )
                    mean_density = np.dot(right_overlap, density) / right_overlap.sum()
                    reflected_q = OPPOSITE[q]
                    coefficient = (
                        3.0
                        * mean_density
                        * WEIGHT[reflected_q]
                        * CY[reflected_q]
                        * (1.0 + 3.0 * CY[reflected_q] * mean_velocity)
                    )
                    next_populations[-2:, reflected_q] += (
                        right_overlap[-2:]
                        * coefficient
                        * (velocity[-2:] - mean_velocity)
                        / fluid_volume[-2:]
                    )
            else:
                direct_volume = fluid_volume - left_overlap
                next_populations[:-1, q] += (
                    direct_volume[1:] * post_collision[1:, q] / fluid_volume[:-1]
                )
                reflected = np.dot(left_overlap, post_collision[:, q])
                next_populations[:2, OPPOSITE[q]] += (
                    left_overlap[:2] * reflected / fluid_volume[:2]
                )
                if correction == "gradient":
                    slope = 3.0 * WEIGHT[OPPOSITE[q]] * CY[OPPOSITE[q]] * left_gradient
                    next_populations[:2, OPPOSITE[q]] += (
                        left_overlap[:2] * slope * centered_distance / fluid_volume[:2]
                    )
                elif correction == "local_velocity":
                    mean_velocity = np.dot(left_overlap, velocity) / left_overlap.sum()
                    mean_density = np.dot(left_overlap, density) / left_overlap.sum()
                    reflected_q = OPPOSITE[q]
                    coefficient = (
                        3.0
                        * mean_density
                        * WEIGHT[reflected_q]
                        * CY[reflected_q]
                        * (1.0 + 3.0 * CY[reflected_q] * mean_velocity)
                    )
                    next_populations[:2, reflected_q] += (
                        left_overlap[:2]
                        * coefficient
                        * (velocity[:2] - mean_velocity)
                        / fluid_volume[:2]
                    )
        populations = next_populations

    velocity = (populations @ CY + 0.5 * force) / populations.sum(axis=1)
    # Compare volume-averaged Poiseuille velocity, including cut-cell widths.
    exact = (
        force
        / (2.0 * viscosity)
        * ((x - wall_offset) * (cells - wall_offset - x) - fluid_volume**2 / 12.0)
    )
    mass = np.dot(fluid_volume, populations.sum(axis=1)) / fluid_volume.sum()
    assert abs(mass - 1.0) < 1.0e-10
    point_error = np.abs(velocity - exact)
    mean_error = np.dot(fluid_volume, point_error) / fluid_volume.sum()
    return (
        float(np.max(point_error)),
        float(mean_error),
        float(mass),
        float(velocity[0]),
    )


if __name__ == "__main__":
    for correction in ["none", "gradient", "local_velocity"]:
        previous_max = None
        previous_l1 = None
        for cells in [8, 16, 32]:
            max_error, l1_error, mass, _ = channel_error(cells, 0.25, correction)
            max_ratio = (
                "--" if previous_max is None else f"{previous_max / max_error:.3f}"
            )
            l1_ratio = "--" if previous_l1 is None else f"{previous_l1 / l1_error:.3f}"
            print(
                f"cells={cells:2d} correction={correction} "
                f"max_error={max_error:.9g} max_ratio={max_ratio} "
                f"l1_error={l1_error:.9g} l1_ratio={l1_ratio} "
                f"mass={mass:.12g}"
            )
            previous_max = max_error
            previous_l1 = l1_error
    for correction in ["none", "gradient"]:
        max_error, l1_error, mass, first_velocity = channel_error(16, 0.75, correction)
        print(
            f"cells=16 wall_offset=0.75 correction={correction} "
            f"max_error={max_error:.9g} l1_error={l1_error:.9g} "
            f"first_velocity={first_velocity:.9g} mass={mass:.12g}"
        )
    previous_l1 = None
    for cells in [8, 16, 32]:
        max_error, l1_error, mass, first_velocity = channel_error(
            cells, 0.75, "local_velocity"
        )
        l1_ratio = "--" if previous_l1 is None else f"{previous_l1 / l1_error:.3f}"
        print(
            f"cells={cells:2d} wall_offset=0.75 correction=local_velocity "
            f"max_error={max_error:.9g} l1_error={l1_error:.9g} "
            f"l1_ratio={l1_ratio} first_velocity={first_velocity:.9g} "
            f"mass={mass:.12g}"
        )
        previous_l1 = l1_error
