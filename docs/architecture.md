# Architecture

[A 2D Dynamics Engine for Articulated Robots](../README.md) is implemented in `src/planar_dynamics`. See [Standalone Usage](standalone_usage.md) and [Standalone Testing](testing.md).


---



## Table of Contents

- [Physical model](#physical-model)
- [Equations of motion](#equations-of-motion)
- [Integration](#integration)
- [Important Notes](#important-notes)


---



## Physical model

`chain.Chain` stores a length and mass for each uniform slender rod. Joint angles are relative. The first angle is measured counterclockwise from the horizontal positive x-axis. The absolute heading and angular rate of rod $i$ are sums through joint $i$. The centre of mass lies halfway along the rod.


---



## Equations of motion

The original script contained separate Newton–Euler systems for one, two and three rods. `Chain.acceleration` generalizes these balances to any positive link count. A forward pass computes centre accelerations. A backward sum from the unloaded tip gives each joint reaction, then its moment about the rod centre and the transmitted torque. Evaluating this inverse model at zero acceleration yields the bias. Unit joint accelerations with gravity and rates disabled give the columns of the inertia matrix.

`Chain.projected_acceleration` independently projects rigid-body balances onto joint coordinates for comparison. Let $J_i$ map relative rates to centre velocity, $a_i$ sum rates through rod $i$, and $I_i=m_i l_i^2/12$ denote centre inertia. Then

$$
M = Σ_i (m_i J_i^T J_i + I_i a_i^T a_i)
$$

For zero joint acceleration the centre acceleration $c_i$ follows from the centripetal terms of all upstream rods and half the current rod. With downward gravity vector $g$, viscous coefficient $b$ and applied torque $τ$, solve

$$
M \ddot q = τ - b \dot q - Σ_i m_i J_i^T(c_i-g).
$$

The implementation solves the dense linear system directly. Positive lengths and masses exclude massless links.


---



## Integration

`step` evaluates acceleration once at the initial state. It advances angles by $h \dot q + h^2 \ddot q / 2$ and rates by $h \ddot q$, where $h$ is the interval in seconds. Both increments use the original rates. Reducing the interval is necessary to assess numerical convergence.


---



> ## IMPORTANT NOTES
>
> The integrator assumes constant acceleration within one interval. Long runs can accumulate energy error.
