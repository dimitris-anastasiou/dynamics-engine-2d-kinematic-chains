# `planar_dynamics` Standalone Testing

Check the [Python API](standalone_usage.md) and [model assumptions](architecture.md). All tests run on CPU and require no external datasets or hardware.


---



## Table of Contents

- [Setup](#setup)
- [Software Tests](#software-tests)
- [Coverage](#coverage)
- [Important Notes](#important-notes)


---



## Setup

From the repository root after [installation](../README.md#installation), install the test extra in the same virtual environment. Reinstall after source changes.

```bash
source .venv/bin/activate
python -m pip install '.[test]'
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
```


---



## Software Tests

From the same shell, run the complete suite, select a focused case or list tests without executing them.

```bash
python -m pytest -v
python -m pytest -k rod
python -m pytest --collect-only
```

| Test file | Checks |
|---|---|
| `test_chain.py` | Horizontal rod, coupled two-link bias, endpoint geometry, rest and invalid inputs |
| `test_cli.py` | Installed module output for a two-link state |


---



## Coverage

From the same directory, start with fresh counters. The source setting in `pyproject.toml` measures the installed `planar_dynamics` package including the command entry point. It excludes tests, test support, generated build files and third-party dependencies.

```bash
coverage erase
coverage run -m pytest -v
coverage report -m
coverage html
python -m webbrowser "file://$PWD/htmlcov/index.html"
```


---



> ## IMPORTANT NOTES
>
> The integrator assumes constant acceleration within one interval. Long runs can accumulate energy error.
