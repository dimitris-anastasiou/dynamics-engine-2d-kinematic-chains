"""Check analytical single and coupled rod accelerations."""

import numpy as np
import pytest

from planar_dynamics.chain import Chain


pytestmark = pytest.mark.unit


def test_rod() -> None:
    """
    Recover the horizontal rod acceleration and a single position increment.
    """
    # Use a two-metre rod with known base inertia and gravitational moment.
    arm = Chain([2], [3], friction=0.2)
    initial = np.array([0., 1.])
    acceleration = (1 - 0.2 - 3 * 9.81) / 4
    result = arm.step(initial, [1], 0.1)
    np.testing.assert_allclose(result, [0.1 + 0.005 * acceleration, 1 + 0.1 * acceleration])
    np.testing.assert_array_equal(initial, [0, 1])


def test_two_links() -> None:
    """
    Check inertial coupling and velocity bias against a closed-form two-link arm.
    """
    # Use unit rods at a right angle and no gravity.
    arm = Chain([1, 1], [1, 1], gravity=0)
    inertia = np.array([[5 / 3, 1 / 3], [1 / 3, 1 / 3]])
    acceleration = arm.acceleration([0, np.pi / 2, 1, 2], [0, 0])
    np.testing.assert_allclose(inertia @ acceleration, [4, -0.5])


@pytest.mark.parametrize('size', [1, 2, 3, 5])
def test_projection(size: int) -> None:
    """
    Compare recursive reactions with independent Jacobian projection.

    Args:
        size: Number of rods in the test chain.
    """
    # Exercise unequal masses, nonzero rates and viscous losses.
    random = np.random.default_rng(size)
    chain = Chain(random.uniform(0.5, 2, size), random.uniform(1, 3, size), friction=0.15)

    # Compare each loaded configuration in relative joint coordinates.
    for _ in range(10):
        state = random.normal(size=2 * size)
        torque = random.normal(size=size)
        expected = chain.projected_acceleration(state, torque)
        np.testing.assert_allclose(chain.acceleration(state, torque), expected, atol=1e-10)
