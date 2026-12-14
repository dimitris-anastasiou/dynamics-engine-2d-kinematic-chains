# Planar Rigid-Body Dynamics for Serial Chains

`planar_dynamics` computes the motion of a fixed-base planar serial chain from joint torques. It uses NumPy and runs without the original course framework.

- **Forward dynamics** solves the coupled equations for any positive link count.
- **Kinematics** returns endpoint position and velocity in the base frame.
- **Integration** returns a fresh state and leaves caller arrays unchanged.

The package models uniform rods and revolute joints. It excludes contact, joint stops, external loads beyond gravity and the original GUI.

| Document | Contents |
|---|---|
| [Architecture](docs/architecture.md) | Model assumptions, equations and algorithm |
| [Standalone Usage](docs/standalone_usage.md) | Installation, API and input conventions |
| [Standalone Testing](docs/testing.md) | Software tests and coverage |


---



## Table of Contents

- [Original Demonstrations](#original-demonstrations)
- [Installation & Setup](#installation--setup)
  - [Dependencies](#dependencies)
  - [Installation](#installation)
- [Usage](#usage)
- [Important Notes](#important-notes)


---



## Original Demonstrations

| 3-Link Robot | 2-Link Robot | 1-Link Robot |
|---|---|---|
| [![YouTube Video 1](https://img.youtube.com/vi/vBX-3_Odsxo/0.jpg)](https://www.youtube.com/watch?v=vBX-3_Odsxo) | [![YouTube Video 2](https://img.youtube.com/vi/mm9u_s_-hEk/0.jpg)](https://www.youtube.com/watch?v=mm9u_s_-hEk) | [![YouTube Video 3](https://img.youtube.com/vi/hCSBlupd65Y/0.jpg)](https://www.youtube.com/watch?v=hCSBlupd65Y) |

These videos show the original external environment. The linked recordings are historical examples.


---



## Installation & Setup


### Dependencies

Use Python 3.10 or newer, Git and a shell with `venv` support. CI runs on Python 3.12.


### Installation

In Bash on Linux, clone the repository and install it into a fresh environment.

```bash
git clone https://github.com/dimitris-anastasiou/dynamics-engine-2d-kinematic-chains.git
cd dynamics-engine-2d-kinematic-chains
# To review an open dev branch, uncomment the next line before building.
# git switch --track origin/dev
python3 -m venv .venv
source .venv/bin/activate
python -m pip install .
```


---



## Usage

From the repository root with the environment active, run the CPU example.

```bash
python -m planar_dynamics
```

See [Standalone Usage](docs/standalone_usage.md) to use the package in your own software and [Architecture](docs/architecture.md) for the assumptions behind the output. [MIT license](LICENSE).


---



> ## IMPORTANT NOTES
>
> The integrator assumes constant acceleration within one interval. Long runs can accumulate energy error.
