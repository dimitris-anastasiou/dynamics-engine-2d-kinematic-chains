# Standalone Usage

Use `planar_dynamics` as an installed Python package. See [Architecture](architecture.md), [Standalone Testing](testing.md) and the [README](../README.md).


---



## Table of Contents

- [Installation](#installation)
- [Python API](#python-api)
- [Important Notes](#important-notes)


---



## Installation

Use Python 3.10 or newer, Git and a shell with `venv` support. CI runs on Python 3.12. From the repository root in a fresh Bash shell, run

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install .
```


---



## Python API

In the same shell, run the example below.

```bash
python - <<'PY'
from planar_dynamics.chain import Chain

arm = Chain([2.0], [3.0], friction=0.2)
state = arm.step([0.0, 1.0], [1.0], 0.1)
print(state)
print(arm.tip(state))
PY
```

The one-link example returns an angle near 0.06421 rad and a rate near 0.28425 rad/s. `Chain(lengths, masses, friction=0.0, gravity=9.81)` expects metres, kilograms, N m s/rad and m/s². Supply flat arrays with all angles first, then all rates, base joint first within each block. Use one torque per joint in N m. `acceleration` returns rad/s². `tip` returns two length-two vectors in metres and m/s.

The earlier `ArmDynamicsStudent.dynamics_step` depended on missing framework helpers. Replace it with `arm.step(state, torque, dt)`. Flatten column vectors before calling. The default module command prints one two-link step.


---



> ## IMPORTANT NOTES
>
> The integrator assumes constant acceleration within one interval. Long runs can accumulate energy error.
