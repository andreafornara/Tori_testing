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

## Finding tori: the two calls

```python
from tori_functions import load, launch_tori, tori_at

the_map = load('lattices/lhc/lhc_top_b1_oct0.json', device=0, nemitt=2.5e-6, start='bptdv.a4l1.b1')
result = launch_tori(the_map, n_tori=20, n_frequencies=41, max_jx=18., max_jy=18., layout='fan', n_rays=50)
```

**`load(path, device, nemitt, start)`**: the one-turn map of the line.

| Argument | Meaning |
|---|---|
| `path` | the line, an Xsuite `.json` file |
| `device` | the GPU, numbered as in `nvidia-smi` |
| `nemitt` | normalized emittance [m]: the coordinates are in beam sigmas. `None`: unit coordinates (Hénon lines) |
| `start` | the element where the tori are observed; `None`: the start of the line |

**`launch_tori(the_map, n_tori, n_frequencies, max_jx, max_jy=0, layout='diagonal', n_rays=7, limit=0.5)`**: tori
equally spaced in amplitude r = sqrt(2 J) along rays from the origin.

| Argument | Meaning |
|---|---|
| `n_tori` | tori per ray (`'grid'`: per side) |
| `n_frequencies` | harmonics per plane, odd: \|m\| <= (n_frequencies - 1) / 2 |
| `max_jx`, `max_jy` | largest actions; in sigmas J = r^2 / 2, so 6 sigma is J = 18. `max_jy=0`: tori on the x axis only |
| `layout` | `'diagonal'`: one ray up to (max_jx, max_jy); `'fan'`: `n_rays` rays from the x axis to the y axis; `'grid'`: n_tori x n_tori tori |
| `limit` | stop rule [um]: a torus is converged when a Newton step moves it by less than this. Unit coordinates count as metres |

**`tori_at(the_map, J, n_frequencies, limit=0.5)`**: the tori at given actions, e.g. one torus with `J=[[Jx, Jy]]`.
With `through=True`, `J` holds points `(x, px)` or `(x, px, y, py)` instead, and each torus passes through its point:
x = Re z_x(0), px = -Im z_x(0) (same in y). `result['J']` is then the action found.

Both return a dict of arrays (save it with `np.savez(path, **result)`), one entry per torus:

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
| `examples/one_torus.py` | a few tori at chosen actions (`tori_at`): tunes and shape |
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
