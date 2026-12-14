"""Compare the general chain against independent analytical cases."""

import numpy as np
import pytest

from planar_dynamics.chain import Chain


# ----------------------------------------------------------------------------------------------
# Physical invariants
# ----------------------------------------------------------------------------------------------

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


@pytest.mark.parametrize('count', [1, 2, 3, 5])
def test_chain(count: int) -> None:
    """
    Check endpoint geometry and rest for different chain lengths.

    Args:
        count: Number of uniform links.
    """
    # At zero gravity an unforced stationary chain stays at rest.
    arm = Chain([1] * count, [1] * count, gravity=0)
    state = np.zeros(2 * count)
    np.testing.assert_allclose(arm.step(state, np.zeros(count), 0.1), state)

    # Rotate only the base joint and verify the entire chain follows.
    state[count] = 1
    np.testing.assert_allclose(arm.tip(state), [[count, 0], [0, count]])


def test_invalid_inputs() -> None:
    """
    Reject invalid geometry, measurements and integration durations.
    """
    # Prevent singular or nonphysical systems.
    for lengths, masses in [([], []), ([1], [0]), ([1], [1, 2]), ([np.nan], [1])]:
        with pytest.raises(ValueError):
            Chain(lengths, masses)
    with pytest.raises(ValueError):
        Chain([1], [1], friction=-1)

    # Reject unusable integration intervals.
    with pytest.raises(ValueError):
        Chain([1], [1]).step([0, 0], [0], 0)
