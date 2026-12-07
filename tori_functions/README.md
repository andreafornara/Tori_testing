# tori_functions

The package. A torus is a function K(theta) of two angles theta = (theta_x, theta_y), stored on a grid of angles, with
tunes Q. It is invariant when one turn of the map moves every point of it by 2 pi Q in angle:
M(K(theta)) = K(theta + 2 pi Q). Its spectrum c holds the Fourier coefficients of x - i p_x and y - i p_y.

How the files call each other:

```
find_tori (launch.py)  ->  load (line.py): the xt.Line as a one-turn map on the GPU
          |
          +->  solve (solve.py)  ->  step (newton_step.py)  ->  fourier.py
          |
          v
      result dict  ->  resonances (resonances.py): the lines that drive the tori, from their spectra
```

| File | What it does |
|---|---|
| `line.py` | `load`: takes a copy of the Xsuite line, finds its closed orbit and normalizing matrix, builds the GPU tracker. Returns the one-turn map in normalized coordinates (beam sigmas, or unit coordinates) |
| `launch.py` | `find_tori`: load the line, decide where the tori start (circles of the linear map), solve them in batches that fit in the free GPU memory (`GPU_BYTES` per torus and point of its grid of angles), retry those not converged once from a converged neighbour, and return the result dict |
| `solve.py` | the Newton loop: all the map calls, the stop rule (`um_limit`), which tori are converged or lost |
| `newton_step.py` | one Newton step: the correction of the torus and of its tunes, harmonic by harmonic |
| `resonances.py` | `resonances`: on the result of `find_tori`, the resonance lines that cross the tune footprint and their power on every torus (harmonics (1, 0) ± n and (0, 1) ± n relative to the linear harmonic). No map call |
| `fourier.py` | operations on functions of the angles by FFT: shift by 2 pi Q, derivative, band cut, spectrum, actions |

## The Newton step, in short

- The error of a torus is E = M(K(theta)) - K(theta + 2 pi Q).
- The correction is written in the frame of the torus: along it (L = dK/dtheta) and across it (N, the direction in
  which the actions change). In this frame the equation splits harmonic by harmonic, each harmonic m divided by
  1 - e^{2 pi i m.Q}.
- A harmonic whose divisor is smaller than a threshold is left as it is (near a resonance it would blow up):
  `launch.RESONANCE` = 1e-5 for a tracked lattice, `launch.RESONANCE_ROUNDOFF` = 1e-3 for a map exact to round-off
  (Hénon).
- The twist (how the tunes change with the actions) comes from the nearest tori of the grid (`launch.nearest_pairs`),
  at no extra cost (all tori keep their angle origins at zero, so neighbours line up). A torus without two
  neighbours in independent directions, or whose error does not go down with that twist, takes it from the map by
  finite differences (a few more map calls).
- A torus through a point is solved like a torus at given actions, with its angle origins at zero; after every step
  the angle phi of the point on the torus and the actions move so that K(phi) = point (`newton_step.aim`). At the end
  the angles are shifted so that K(0) = point.
- Tori on an axis (J_y = 0 or J_x = 0) have one angle; the plane at rest is corrected as a rotation by its linear tune.
- A torus stops when a step moves it by less than `um_limit` (converged), when it loses a particle, or when its error
  grows larger than the torus (diverged). The last two keep their last torus and are marked not converged.
