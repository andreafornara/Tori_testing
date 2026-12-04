# Invariant tori of Xsuite lines

Finds the invariant tori of the 4D one-turn map of an Xsuite line (longitudinal plane frozen, delta = 0) and their
Fourier spectra, on a GPU. Each torus is solved on its own by a Newton method, and many tori are solved together in
one batch. From the spectra come the resonances that each torus feels and its nonlinear distortion.

## Install

Python 3.12 and an NVIDIA GPU with CUDA.

```bash
bash install_python.sh [PREFIX]    # Miniforge + requirements.txt in PREFIX (default ./python); touches nothing else
```

Or install the pinned versions of `requirements.txt` in your own environment.

## Finding tori

```python
import numpy as np
from tori_functions import load, find_tori

line = load('lattices/lhc/lhc_top_b1_oct0.json', device=0, nemitt=2.5e-6, start='bptdv.a4l1.b1')
result = find_tori(line, [18., 18.], n_frequencies=41)                              # one torus at (Jx, Jy)
result = find_tori(line, [[0.5, 0., 0.3, 0.], [2., 0., 0., 0.]], 41, coordinates='points')   # through 2 points
```

**`load(path, device, nemitt, start)`**: the one-turn map of the line.

| Argument | Meaning |
|---|---|
| `path` | the line, an Xsuite `.json` file |
| `device` | the GPU, numbered as in `nvidia-smi` |
| `nemitt` | normalized emittance [m]: the coordinates are in beam sigmas. `None`: unit coordinates (Hénon lines) |
| `start` | the element where the tori are observed; `None`: the start of the line |

**`find_tori(line, grid, n_frequencies, um_limit=0.5, coordinates='actions')`**: the tori of the grid.

| Argument | Meaning |
|---|---|
| `line` | the loaded map (`load`) |
| `grid` | one torus per entry of the last axis: `(Jx, Jy)`, or with `coordinates='points'` `(x, px)` or `(x, px, y, py)` |
| `n_frequencies` | harmonics per plane, odd: \|m\| <= (n_frequencies - 1) / 2 |
| `um_limit` | stop rule [um]: a torus is converged when a Newton step moves it by less than this. Unit coordinates count as metres |
| `coordinates` | `'actions'`: the torus at these actions (in sigmas J = r^2 / 2, so 6 sigma is J = 18); `'points'`: the torus through this point, x = Re z_x(0), px = -Im z_x(0) (same in y); `result['J']` is then the action found |

The shape of `grid`:

| Shape | Tori |
|---|---|
| `(2,)` | one torus |
| `(tori, 2)` or `(tori, 4)` | separate tori: the twist (how the tunes change with the actions) comes from the map, a few more map calls |
| `(rows, columns, 2)`, actions | a lattice: the twist comes from the neighbouring tori, at no extra cost; every row is a ray of the figures (`result['ray']`). The examples build a fan of rays from the x axis to the y axis |

It returns a dict of arrays (save it with `np.savez(path, **result)`), one entry per torus:

| Key | Meaning |
|---|---|
| `J`, `r` | actions and amplitudes sqrt(2 J) |
| `Q` | tunes (NaN for a plane at rest) |
| `c` | spectra c[torus, plane, m_x, m_y] of z = x - i p_x and y - i p_y |
| `converged`, `steps`, `last_step_um` | converged or not, Newton steps, size of the last step |
| `seconds`, `map_points` | time taken and points tracked, for the whole call |

The figures take this dict: `tori_functions/plots.py` and `plots4d.py` (described in [README_tori.md](README_tori.md)).

## Examples

Each example has a **Settings** cell at the top (line, GPU, which tori, harmonics, limit): change it, then run the file
whole, `python examples/lhc.py` from any folder of the repository, or cell by cell (`# %%`, VS Code or Jupyter). The
tori and figures go to `results/`.

| Script | What |
|---|---|
| `examples/one_torus.py` | a few tori at chosen actions or through chosen points: tunes and shape |
| `examples/henon_2d.py` | 2D Hénon: 500 tori, resonances, spectra, tori in phase space |
| `examples/henon_4d.py` | 4D Hénon: 1000 tori, resonances, resonance maps, 2D spectra and tori (HTML) |
| `examples/lhc.py` | LHC at top energy, 1000 tori up to 6 sigma: same figures as 4D Hénon |
| `examples/lhc_distortion.py` | the LHC tori for octupole currents 0-300 A, compared by their nonlinear distortion |

The first LHC run on a GPU compiles the tracking kernel (about 15 min and 18 GB of memory); it is then reused from `.cache/`.

## Benchmarks

One NVIDIA TITAN V GPU, the examples as they are:

| Example | Tori | Harmonics per plane | Converged | Time |
|---|---|---|---|---|
| Hénon 2D | 500 | 511 | 498 | 4 s |
| Hénon 4D | 1000 | 81 | 996 | 15 s |
| LHC top energy, 0-6 sigma | 1000 | 41 | 1000 | 36 s |
| LHC, octupoles 50-300 A | 1000 per current | 41 | 975-1000 | 36-44 s per current |

The LHC times leave out building the tracker (about 1 min per line).

## Repository

| Path | What |
|---|---|
| `tori_functions/` | the package, see [tori_functions/README.md](tori_functions/README.md) |
| `examples/` | the scripts above |
| `lattices/henon/` | Hénon 2D and 4D maps as Xsuite lines ([README](lattices/henon/README.md)) |
| `lattices/lhc/` | HL-LHC beam 1 at top energy, no errors, octupole knob ([README](lattices/lhc/README.md)); only the 0 A line is in git, `set_octupoles.py` builds the others |
| [README_tori.md](README_tori.md) | the figures, how the resonances are found, the distortion D |

Results, logs and compiled kernels are not in git.
