"""Run one deterministic two-link dynamics step."""

from .chain import Chain


if __name__ == '__main__':
    # Print joint positions and velocities after ten milliseconds.
    arm = Chain([1, 1], [1, 1])
    print(arm.step([0, 0, 0, 0], [0, 0], 0.01))
