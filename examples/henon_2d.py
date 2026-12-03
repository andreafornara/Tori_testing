"""Invariant tori of the 2D Hénon line: load the line, decide which tori to track, retrieve and save them, then the figures.
Run the # %% cells one by one, or the whole file from this folder. Unit coordinates."""

# %% Load the line
import sys
sys.path.insert(0, '..')
from pathlib import Path
import numpy as np
from IPython.display import Image
from tori_functions import load, launch_tori, plots

NAME = 'henon_2d_q0.2071'           # also: henon_2d_q0.218
DEVICE = 2                          # GPU (1, 2 or 3)
OUT = Path('../results')/NAME
OUT.mkdir(parents=True, exist_ok=True)
the_map = load(f'../lattices/henon/{NAME}.json', device=DEVICE, nemitt=None)

# %% Decide which tori to track: x tori, equally spaced in amplitude
N_TORI = 500
MAX_R = .37                         # largest amplitude r = sqrt(2 J)
HARMONICS = 511                     # harmonics of a torus (odd): |m| <= 255, on 3 x 255 + 1 angles
LIMIT = 1e-6                        # converged: a Newton step moves the torus by less than this [um]; the Henon coordinates count as m: 1e-12

# %% Retrieve the invariant tori and save them
result = launch_tori(the_map, N_TORI, HARMONICS, max_jx=MAX_R**2/2, limit=LIMIT)
np.savez(OUT/'tori.npz', **result)
print(f'{result["converged"].sum()}/{len(result["r"])} converged, {result["seconds"]:.0f} s')

# %% Postprocess: load the saved tori (the cells above can be skipped)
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
