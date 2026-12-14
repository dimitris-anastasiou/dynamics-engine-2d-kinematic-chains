"""Check installed module output."""

import runpy

import numpy as np
import pytest


pytestmark = pytest.mark.integration


def test_example(capsys: pytest.CaptureFixture) -> None:
    """
    Verify the two-link example emits a finite state.

    Args:
        capsys: Captured standard output.
    """
    # Read the printed coordinates and rates in their reported order.
    runpy.run_module('planar_dynamics', run_name='__main__')
    result = np.fromstring(capsys.readouterr().out.strip('[]\n'), sep=' ')
    assert result.shape == (4,) and np.isfinite(result).all()
