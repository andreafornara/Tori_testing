# Examples

Interactive scripts (`# %%` cells, VS Code or Jupyter). Run them from `examples/`. The cells are, in order:
imports, the line, `find_tori`, `resonances` (4D only), the plots. The plots are shown inline and saved next to the
script.

## The call

```python
tori = find_tori(line, grid, n_frequencies, device=2, nemitt=2.5e-6, start=None, um_limit=.5, coordinates='actions')
```

- `line`: an `xt.Line`.
- `grid`: one torus per row, `(Jx, Jy)` by default. With `coordinates='points'`, a point the torus goes through: `(x, px)` or `(x, px, y, py)`.
- `n_frequencies`: harmonics per plane, an odd number.
- `nemitt`: coordinates in beam sigmas of this normalized emittance. `None` for unit coordinates (the Hénon maps).
- `start`: the element where the tori are observed.
- `um_limit`: a torus has converged when a Newton step moves it by less than this, in µm.

The result `tori` is a dict with one entry per torus: actions `J`, amplitudes `r = sqrt(2J)`, tunes `Q`, spectra `c`
(with `band`) and `converged`. See the [main README](../README.md) for the full list.

The 4D examples then call

```python
res = resonances(tori, order=14)
```

- `res['lines']`: the lines nx Qx + ny Qy = p with |nx| + |ny| <= 14 that cross the tune footprint.
- `res['power']`: for every torus and line, the largest of the harmonics (1, 0) ± n of x and (0, 1) ± n of y, relative
  to the linear harmonic, in log10. Only the spectra are used, no map call.

## The plots

**`henon_2d.py`** ([henon_2d.png](henon_2d.png)): the 2D Hénon map (Q = 0.2071, px += x²).
- Left: 1000 tori by action on the x axis.
- Right: 1000 tori through random (x, px) points.
- Each torus is drawn in (x, px) and coloured by its tune.
- Red x: a torus that did not converge.

**`henon_4d.py`** ([henon_4d.png](henon_4d.png)): the 4D Hénon map (Q = (0.2071, 0.28), px += x² − y²,
py −= 2xy). 1000 tori on a fan of 50 rays from the x axis to the y axis, with 20 amplitudes per ray up to r = 0.15.

**`lhc.py`** ([lhc.png](lhc.png)): HL-LHC beam 1 at top energy with no errors. The octupoles are set by `OCTUPOLES`
(200 A by default), then the tunes (62.31, 60.32) and the chromaticities (5, 6) are rematched.
- The same fan of 1000 tori, up to 6 σ per plane, in beam sigmas of the normalized emittance 2.5 µm.
- The tori are observed at `bptdv.a4l1.b1`.
- The first GPU run compiles the tracking kernel (about 15 min, 18 GB of memory). It is then reused from `.cache/`.

The 4D Hénon and LHC plots have the same three panels:
- **Left, amplitudes** (r_x, r_y): one dot per torus. Red x: a torus that did not converge.
- **Middle, tune footprint**: one dot per torus, with every resonance line nx Qx + ny Qy = p of order up to 14 that
  crosses it.
- **Colour, left and middle**: grey, or the colour of the strongest line on the torus, with an opacity measured on its
  spectrum: the harmonic of that line over the largest nonlinear harmonic of the torus (both relative to the linear
  harmonic). Opaque: the line is the main deformation of the torus. Transparent: the machine's own nonlinearity
  (octupoles, sextupole) deforms it more than the line. Weak lines stay grey, as on the octupole LHC and the Hénon
  map; strong ones, as with long-range beam-beam, show up along the tori that did not converge.
- **Right, spectrum**: log10 |c_m| / |c_(1,0)| of x on the outermost torus of the diagonal, over the harmonics
  (m_x, m_y).
