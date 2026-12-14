"""Balance planar forces and moments recursively from the free tip to the base."""

import numpy as np
from numpy.typing import NDArray


Vector = NDArray[np.float64]


def inverse(
    links: Vector, tangents: Vector, masses: Vector, rates: Vector, acceleration: Vector, gravity: float,
) -> Vector:
    """
    Calculate the joint torques required for a prescribed acceleration.

    Args:
        links: Base-frame rod vectors in metres.
        tangents: Rod vectors rotated counterclockwise by a right angle.
        masses: Link masses in kilograms.
        rates: Relative angular rates in rad/s.
        acceleration: Relative angular accelerations in rad/s squared.
        gravity: Downward acceleration in metres per second squared.

    Returns:
        Proximal actuator torques in N m before joint friction.
    """
    # Propagate angular motion and the tangential and centripetal contributions.
    angular = np.cumsum(acceleration)
    increments = tangents * angular[:, None] - links * np.cumsum(rates)[:, None]**2
    centres = np.cumsum(increments, axis=0) - 0.5 * increments
    centres[:, 1] += gravity

    # Sum distal reactions and include each rod's own translational inertia.
    forces = masses[:, None] * centres
    reactions = np.cumsum(forces[::-1], axis=0)[::-1]

    # Resolve both joint forces about the centre, then add distal torques.
    inertia = masses * np.sum(links**2, axis=1) / 12
    moments = np.sum(tangents * (reactions - 0.5 * forces), axis=1)
    return np.cumsum((moments + inertia * angular)[::-1])[::-1]
