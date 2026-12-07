# Invariant tori of Xsuite lines

Finds the invariant tori of the 4D one-turn map of an Xsuite line (longitudinal plane frozen, delta = 0) and their
Fourier spectra, on a GPU. Each torus is solved on its own by a Newton method, and many tori are solved together in
one batch.

## Install

Python 3.12 and an NVIDIA GPU with CUDA.

```bash
bash install_python.sh [PREFIX]    # Miniforge + requirements.txt in PREFIX (default ./python); touches nothing else
```

Or install the pinned versions of `requirements.txt` in your own environment.

## Finding tori

```python
import xtrack as xt
from tori_functions import find_tori

line = xt.Line.from_json('lattices/lhc/lhc_top_b1_oct0.json')
tori = find_tori(line, [18., 18.], 41, device=2, nemitt=2.5e-6, start='bptdv.a4l1.b1')    # one torus at (Jx, Jy)
tori = find_tori(line, [[.5, 0., .3, 0.], [2., 0., 0., 0.]], 41, device=2, nemitt=2.5e-6,
                 start='bptdv.a4l1.b1', coordinates='points')                               # through 2 points
```

**`find_tori(line, grid, n_frequencies, device=2, nemitt=2.5e-6, start=None, um_limit=0.5, coordinates='actions')`**

| Argument | Meaning |
|---|---|
| `line` | an `xt.Line` (a copy is tracked: the line itself is not changed) |
| `grid` | one torus per entry of the last axis: `(Jx, Jy)`, or with `coordinates='points'` `(x, px)` or `(x, px, y, py)` |
| `n_frequencies` | harmonics per plane, odd: \|m\| <= (n_frequencies - 1) / 2 |
| `device` | the GPU, numbered as in `nvidia-smi` |
| `nemitt` | normalized emittance [m]: the coordinates are in beam sigmas. `None`: unit coordinates (Hénon maps) |
| `start` | the element where the tori are observed; `None`: the start of the line |
| `um_limit` | stop rule [um]: a torus is converged when a Newton step moves it by less than this. Unit coordinates count as metres |
| `coordinates` | `'actions'`: the torus at these actions (in sigmas J = r^2 / 2, so 6 sigma is J = 18); `'points'`: the torus through this point, x = Re z_x(0), px = -Im z_x(0) (same in y); `tori['J']` is then the action found |

`grid` is one torus (`[Jx, Jy]`) or an array of any number of tori, in any order: they are solved in batches that fit
in the free memory of the GPU, each batch a sector of neighbouring tori. The twist (how the tunes change with the actions)
comes from the nearest tori of the grid, at no extra cost; a torus without two neighbours in independent directions
(e.g. a single torus) takes it from the map, a few more map calls per step.

The resonance lines that drive the tori come after, from the spectra alone:

```python
from tori_functions import resonances
res = resonances(tori, order=14)    # res['lines'] (L, 3): (nx, ny, p); res['power'] (tori, L): log10 power
```

`find_tori` returns a dict of arrays (save it with `np.savez(path, **tori)`), one entry per torus:

| Key | Meaning |
|---|---|
| `J`, `r` | actions and amplitudes sqrt(2 J) |
| `Q` | tunes (NaN for a plane at rest; `tunes0`: the linear tunes) |
| `c`, `band` | spectra c[torus, plane, B_x + m_x, B_y + m_y] of z = x - i p_x and y - i p_y, band = (B_x, B_y) |
| `converged`, `steps`, `last_step_um` | converged or not, Newton steps, size of the last step |
| `seconds`, `map_points` | time taken and points tracked, for the whole call |

## Examples

Interactive scripts (`# %%` cells, VS Code or Jupyter), run from `examples/`: imports, the line, the tori, the resonances
(4D only), the plots
(shown inline and saved next to the script).

| Script | What |
|---|---|
| `examples/henon_2d.py` | 2D Hénon map: 1000 tori by action on the x axis and 1000 tori through random (x, px) points, side by side in phase space |
| `examples/henon_4d.py` | 4D Hénon map: 1000 tori by action on a fan of 50 rays x 20 tori; amplitudes, tune footprint, spectrum |
| `examples/lhc.py` | LHC at top energy, octupole knob (200 A by default, tunes and chromaticity rematched): the same fan up to 6 sigma and the same plots |

The first LHC run on a GPU compiles the tracking kernel (about 15 min and 18 GB of memory); it is then reused from `.cache/`.

## Benchmarks

One NVIDIA TITAN V GPU, the examples as they are (time of `find_tori`, without building the tracker):

| Example | Tori | Harmonics per plane | Converged | Time |
|---|---|---|---|---|
| Hénon 2D, by action | 1000 | 511 | 994 | 7 s |
| Hénon 2D, through (x, px) points in the disk r <= 0.37 | 1000 | 511 | 929 | 9 s |
| Hénon 4D, fan | 1000 | 81 | 996 | 15 s |
| LHC top energy, octupoles 200 A, fan up to 6 sigma | 1000 | 41 | 997 | 44 s |

The points outside the stable region of the 2D map do not converge (red x in the plot). The LHC line also takes
about 40 s to rematch on the CPU and 1 min to build the GPU tracker.

## Repository

| Path | What |
|---|---|
| `tori_functions/` | the package, see [tori_functions/README.md](tori_functions/README.md) |
| `examples/` | the scripts above |
| `lattices/lhc/` | HL-LHC beam 1 at top energy, no errors, octupole knob ([README](lattices/lhc/README.md)) |

Results, logs and compiled kernels are not in git.
