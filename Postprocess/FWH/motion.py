"""Rigid motion of V1 reference surfaces at the physical emission time."""

from dataclasses import dataclass
from math import cos, isfinite, sin

import numpy as np


@dataclass(frozen=True)
class RigidPose:
    origin: np.ndarray
    rotation: np.ndarray
    omega: np.ndarray

    @classmethod
    def at(cls, motion, time):
        """Use one absolute phase per region, independent of replay order."""
        if not isfinite(time):
            raise ValueError("nonfinite emission time")
        if motion["motion_type"] == "fixed":
            return cls(np.zeros(3), np.eye(3), np.zeros(3))
        if motion["motion_type"] != "uniform_rotation":
            raise ValueError("unsupported motion type")
        axis = np.asarray(motion["rotation_axis"], dtype=np.float64)
        origin = np.asarray(motion["rotation_origin"], dtype=np.float64)
        if axis.shape != (3,) or not abs(np.linalg.norm(axis) - 1) <= 1e-12:
            raise ValueError("expected a unit rotation axis")
        if origin.shape != (3,) or not np.isfinite(origin).all():
            raise ValueError("invalid rotation origin")
        axis = axis / np.linalg.norm(axis)
        speed = motion["angular_velocity"]
        angle = motion["initial_angle"] + speed * (time - motion["reference_time"])
        if not isfinite(angle):
            raise ValueError("nonfinite rotation phase")
        # Rodrigues matrix for column vectors. Retain initial phase even at rest.
        x, y, z = axis
        skew = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])
        rotation = (
            cos(angle) * np.eye(3)
            + (1 - cos(angle)) * np.outer(axis, axis)
            + sin(angle) * skew
        )
        return cls(origin, rotation, speed * axis)

    def transform(self, points):
        """Return positions and wall velocities, using the same rotated offset."""
        offset = (points - self.origin) @ self.rotation.T
        return self.origin + offset, np.cross(self.omega, offset)

    def rotate(self, vectors):
        return vectors @ self.rotation.T


@dataclass(frozen=True)
class MovingSurface:
    coordinates: np.ndarray
    vertex_velocity: np.ndarray
    centroid: np.ndarray
    normal: np.ndarray
    area: np.ndarray
    wall_velocity: np.ndarray
    normal_velocity: np.ndarray
    velocity: np.ndarray


def moving_surfaces(frame):
    """Yield one surface at a time. Areas and inertial fluid velocities are borrowed."""
    poses = {
        region: RigidPose.at(motion, frame.time)
        for region, motion in frame.motions.items()
    }
    for name, surface in frame.surfaces.items():
        pose = poses[surface["attributes"]["region_id"]]
        geometry = surface["geometry"]
        with np.errstate(over="raise", invalid="raise"):
            vertices, vertex_velocity = pose.transform(geometry["coordinates"])
            centers, wall = pose.transform(geometry["centroid"])
            normals = pose.rotate(geometry["normal"])
            normal_velocity = np.sum(wall * normals, axis=1)
        # V1 already stores inertial absolute velocity. Never rotate or add wall speed again.
        yield (
            name,
            MovingSurface(
                vertices,
                vertex_velocity,
                centers,
                normals,
                geometry["area"],
                wall,
                normal_velocity,
                frame.fields[name]["velocity"],
            ),
        )
