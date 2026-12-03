# tori_functions

The package. A torus is a function K(theta) of two angles theta = (theta_x, theta_y), stored on a grid of angles, with
tunes Q. It is invariant when one turn of the map moves every point of it by 2 pi Q in angle:
M(K(theta)) = K(theta + 2 pi Q). Its spectrum c holds the Fourier coefficients of x - i p_x and y - i p_y.

How the files call each other:

```
load (line.py)  ->  launch_tori / tori_at (launch.py)  ->  solve (solve.py)  ->  step (newton_step.py)  ->  fourier.py
                                 |
                                 v
                        result dict  ->  plots.py, plots4d.py, detect.py, distortion.py
```

| File | What it does |
|---|---|
| `line.py` | `load`: reads an Xsuite line, finds its closed orbit and normalizing matrix, builds the GPU tracker. Returns the one-turn map in normalized coordinates (beam sigmas, or unit coordinates) |
| `launch.py` | `launch_tori`, `tori_at`: decide where the tori start (circles of the linear map), solve them, retry those not converged once from a converged neighbour, and return the result dict |
| `solve.py` | the Newton loop: all the map calls, the stop rule (`limit`), which tori are converged or lost |
| `newton_step.py` | one Newton step: the correction of the torus and of its tunes, harmonic by harmonic |
| `fourier.py` | operations on functions of the angles by FFT: shift by 2 pi Q, derivative, band cut, spectrum, actions |
| `detect.py` | which resonances n.Q = p every torus feels, from its spectrum |
| `distortion.py` | the nonlinear distortion D of every torus: the power of its nonlinear harmonics over the linear one |
| `plots.py`, `plots4d.py` | the figures (PNG and HTML), see [../README_tori.md](../README_tori.md) |

## The Newton step, in short

- The error of a torus is E = M(K(theta)) - K(theta + 2 pi Q).
- The correction is written in the frame of the torus: along it (L = dK/dtheta) and across it (N, the direction in
  which the actions change). In this frame the equation splits harmonic by harmonic, each harmonic m divided by
  1 - e^{2 pi i m.Q}.
- A harmonic whose divisor is smaller than a threshold is left as it is (near a resonance it would blow up):
  `launch.RESONANCE` = 1e-5 for a tracked lattice, `launch.RESONANCE_ROUNDOFF` = 1e-3 for a map exact to round-off
  (Hénon).
- The twist (how the tunes change with the actions) comes from the neighbouring tori of the layout, at no extra cost.
  `tori_at` has no neighbours: it takes the twist from the map by finite differences (a few more map calls).
- Tori on an axis (J_y = 0 or J_x = 0) have one angle; the plane at rest is corrected as a rotation by its linear tune.
- A torus stops when a step moves it by less than `limit` um (converged), when it loses a particle, or when its error
  grows larger than the torus (diverged). The last two keep their last torus and are marked not converged.
