"""Check endpoint geometry, equilibrium and invalid inputs."""

import numpy as np
import pytest

from planar_dynamics.chain import Chain


pytestmark = pytest.mark.unit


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
