"""Invariant tori of the 2D Hénon map: 500 tori along the x axis, their spectra and resonances.
Run it whole (python examples/henon_2d.py) or cell by cell (# %%). Change only the Settings cell."""

# %% Settings
LINE = 'lattices/henon/henon_2d_q0.2071.json'   # the line, from the repository folder (also henon_2d_q0.218.json)
GPU = 2                                         # GPU number, as in nvidia-smi
EMITTANCE = None                                # None: unit coordinates (Hénon); a number: beam sigmas of this emittance [m]

N_TORI = 500                                    # tori, equally spaced in amplitude r = sqrt(2 J) along the x axis
MAX_R = .37                                     # largest amplitude
HARMONICS = 511                                 # harmonics per plane (odd): |m| <= 255
LIMIT = 1e-6                                    # converged when a Newton step moves the torus by less than this [um]
                                                # (unit coordinates count as metres: a step of 1e-12)

# %% Paths and imports
import sys
from pathlib import Path
here = Path(__file__).resolve().parent if '__file__' in globals() else Path.cwd()
REPO = next(p for p in [here, *here.parents] if (p/'tori_functions').is_dir())
sys.path.insert(0, str(REPO))
import numpy as np
from IPython.display import Image
from tori_functions import load, find_tori, plots

OUT = REPO/'results'/Path(LINE).stem
OUT.mkdir(parents=True, exist_ok=True)

# %% Load the line
line = load(REPO/LINE, device=GPU, nemitt=EMITTANCE)

# %% Find the tori and save them
# the grid: one ray (one row) along the x axis, N_TORI tori, actions (Jx, Jy) = (r^2 / 2, 0)
r = MAX_R*np.arange(1, N_TORI+1)/N_TORI
grid = np.stack([r**2/2, 0*r], axis=1)[None]                         # (1, N_TORI, 2)
result = find_tori(line, grid, HARMONICS, um_limit=LIMIT)
np.savez(OUT/'tori.npz', **result)
print(f'{result["converged"].sum()}/{len(result["r"])} converged, {result["seconds"]:.0f} s')

# %% Figures, from the saved tori (the cells above can be skipped)
result = dict(np.load(OUT/'tori.npz'))

# %% Resonances: the resonant tori in phase space and the harmonics m Q mod 1
plots.resonance_web(result, OUT/'resonance_web.png')
Image(OUT/'resonance_web.png')

# %% Spectra of all the tori against the amplitude
plots.march_spectra(result, OUT/'march_spectra.png')
Image(OUT/'march_spectra.png')

# %% Spectra, HTML: open it in a browser
plots.march_spectra_slider(result, OUT/'march_spectra.html')

# %% Tori in phase space
plots.tori_2d(result, OUT/'tori.png')
Image(OUT/'tori.png')
