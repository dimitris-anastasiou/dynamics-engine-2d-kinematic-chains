"""Forward dynamics of a fixed-base planar chain of uniform slender rods."""

from collections.abc import Sequence

import numpy as np
from numpy.typing import ArrayLike, NDArray

from .newton_euler import inverse


Vector = NDArray[np.float64]


# ----------------------------------------------------------------------------------------------
# Model inputs
# ----------------------------------------------------------------------------------------------

def _vector(values: ArrayLike, size: int) -> Vector:
    """
    Copy a finite vector of the expected length.

    Args:
        values: Coordinates or physical parameters.
        size: Required number of scalar entries.

    Returns:
        One-dimensional floating-point array.
    """
    # Reject column vectors to prevent accidental broadcasting.
    result = np.array(values, dtype=float)
    if result.shape != (size,) or not np.isfinite(result).all():
        raise ValueError(f'Expected {size} finite values')
    return result


class Chain:
    """Relative joint angles increase counterclockwise from the positive x-axis."""


    def __init__(
        self,
        lengths: Sequence[float],
        masses: Sequence[float],
        friction: float = 0.0,
        gravity: float = 9.81,
    ) -> None:
        """
        Configure a planar arm with one revolute joint per link.

        Args:
            lengths: Rod lengths in metres, base first.
            masses: Rod masses in kilograms.
            friction: Common viscous damping coefficient in N m s/rad.
            gravity: Downward acceleration in metres per second squared.
        """
        # Check the physical parameters before building inertia terms.
        self.size = len(lengths)
        self.lengths = _vector(lengths, self.size)
        self.masses = _vector(masses, self.size)
        if not self.size or np.any(self.lengths <= 0) or np.any(self.masses <= 0):
            raise ValueError('Use positive lengths and masses')
        self.friction, self.gravity = _vector([friction, gravity], 2)
        if self.friction < 0 or self.gravity < 0:
            raise ValueError('Use nonnegative friction and gravity')

        # Map relative rates to absolute rod rates and end vectors to rod centres.
        self._ancestors = np.tril(np.ones((self.size, self.size)))
        self._centres = self._ancestors - 0.5 * np.eye(self.size)
        inertia = self.masses * self.lengths**2 / 12
        self._rotational = self._ancestors.T @ np.diag(inertia) @ self._ancestors


    # ----------------------------------------------------------------------------------------------
    # Kinematics and dynamics
    # ----------------------------------------------------------------------------------------------

    def _geometry(self, state: ArrayLike) -> tuple[Vector, Vector, Vector]:
        """
        Resolve planar link vectors and relative rates.

        Args:
            state: Joint angles followed by joint rates.

        Returns:
            Link vectors, their angular derivatives and relative joint rates.
        """
        # Convert each accumulated heading to a base-frame rod vector.
        angles, rates = np.split(_vector(state, 2 * self.size), 2)
        headings = np.cumsum(angles)
        links = self.lengths[:, None] * np.column_stack((np.cos(headings), np.sin(headings)))
        tangents = np.column_stack((-links[:, 1], links[:, 0]))
        return links, tangents, rates


    def tip(self, state: ArrayLike) -> tuple[Vector, Vector]:
        """
        Evaluate end-effector kinematics.

        Args:
            state: Joint angles in radians followed by rates in rad/s.

        Returns:
            Base-frame endpoint position and velocity in metres and m/s.
        """
        # Sum contributions from all rods including upstream rotation.
        links, tangents, rates = self._geometry(state)
        return links.sum(axis=0), np.cumsum(rates) @ tangents


    def acceleration(self, state: ArrayLike, torque: ArrayLike) -> Vector:
        """
        Solve the Newton–Euler balances for arbitrary chain lengths.

        Args:
            state: Relative angles followed by joint rates.
            torque: Actuator torques in N m, base first.

        Returns:
            Relative joint accelerations in rad/s squared.
        """
        # Separate gravity, velocity and damping from the inertial response.
        links, tangents, rates = self._geometry(state)
        zero = np.zeros(self.size)
        bias = inverse(links, tangents, self.masses, rates, zero, self.gravity)
        applied = _vector(torque, self.size) - self.friction * rates

        # Each unit acceleration gives one column of the joint inertia matrix.
        columns = [inverse(links, tangents, self.masses, zero, axis, 0.0) for axis in np.eye(self.size)]
        return np.linalg.solve(np.column_stack(columns), applied - bias)


    def projected_acceleration(self, state: ArrayLike, torque: ArrayLike) -> Vector:
        """
        Solve for relative joint accelerations using centre-of-mass Jacobians.

        Args:
            state: Joint angles followed by joint rates.
            torque: One actuator torque per joint in N m.

        Returns:
            Joint accelerations in rad/s squared.
        """
        # Evaluate centripetal acceleration with joint accelerations held at zero.
        links, tangents, rates = self._geometry(state)
        bias = self._centres @ (-links * np.cumsum(rates)[:, None]**2)
        bias[:, 1] += self.gravity

        # Project the two Cartesian force balances into joint coordinates.
        mass = self._rotational.copy()
        force = _vector(torque, self.size) - self.friction * rates

        # Accumulate the x and y terms of the joint-space balance.
        for axis in range(2):
            jacobian = (self._centres * tangents[:, axis]) @ self._ancestors
            mass += jacobian.T @ (self.masses[:, None] * jacobian)
            force -= jacobian.T @ (self.masses * bias[:, axis])

        # Solve for relative joint accelerations without an explicit inverse.
        return np.linalg.solve(mass, force)


    def step(self, state: ArrayLike, torque: ArrayLike, dt: float) -> Vector:
        """
        Advance one interval with acceleration held at its initial value.

        Args:
            state: Joint angles followed by rates.
            torque: Applied torques in N m.
            dt: Positive duration in seconds.

        Returns:
            A new state with angles first and rates second.
        """
        # Compute both increments from the same initial rates.
        if not np.isfinite(dt) or dt <= 0:
            raise ValueError('Expected positive finite dt')
        acceleration = self.acceleration(state, torque)
        angles, rates = np.split(np.asarray(state), 2)
        return np.concatenate((angles + dt * rates + 0.5 * dt**2 * acceleration, rates + dt * acceleration))
