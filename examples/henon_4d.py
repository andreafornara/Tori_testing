"""Invariant tori of the 4D Hénon map: 1000 tori on a fan of rays, their spectra and resonances.
Run it whole (python examples/henon_4d.py) or cell by cell (# %%). Change only the Settings cell."""

# %% Settings
LINE = 'lattices/henon/henon_4d_q0.2071_0.28.json'  # the line, from the repository folder
GPU = 2                                         # GPU number, as in nvidia-smi
EMITTANCE = None                                # None: unit coordinates (Hénon); a number: beam sigmas of this emittance [m]

RAYS = 50                                       # rays from the x axis to the y axis
TORI_PER_RAY = 20                               # tori per ray, equally spaced in amplitude r = sqrt(2 J)
MAX_R = .15                                     # largest amplitude per plane
HARMONICS = 81                                  # harmonics per plane (odd): |m| <= 40
LIMIT = 1e-6                                    # converged when a Newton step moves the torus by less than this [um]
                                                # (unit coordinates count as metres: a step of 1e-12)
METHOD = 'spectra'                              # how the figures find the resonances: 'spectra' or 'tunes'

# %% Paths and imports
import sys
from pathlib import Path
here = Path(__file__).resolve().parent if '__file__' in globals() else Path.cwd()
REPO = next(p for p in [here, *here.parents] if (p/'tori_functions').is_dir())
sys.path.insert(0, str(REPO))
import numpy as np
from IPython.display import Image
from tori_functions import load, find_tori, plots, plots4d

OUT = REPO/'results'/Path(LINE).stem
OUT.mkdir(parents=True, exist_ok=True)

# %% Load the line
line = load(REPO/LINE, device=GPU, nemitt=EMITTANCE)

# %% Find the tori and save them
# the grid: RAYS rays (rows) from the x axis to the y axis, TORI_PER_RAY tori on each, actions (Jx, Jy) = r^2 / 2
phi = np.radians(np.linspace(0, 90, RAYS))
ends = np.stack([np.cos(phi), np.sin(phi)], axis=1)
ends[0, 1] = ends[-1, 0] = 0                                          # the axes exactly
r = MAX_R*np.arange(1, TORI_PER_RAY+1)/TORI_PER_RAY
grid = (r[None, :, None]*ends[:, None, :])**2/2                       # (RAYS, TORI_PER_RAY, 2)
result = find_tori(line, grid, HARMONICS, um_limit=LIMIT)
np.savez(OUT/'tori.npz', **result)
print(f'{result["converged"].sum()}/{len(result["r"])} converged, {result["seconds"]:.0f} s')

# %% Figures, from the saved tori (the cells above can be skipped)
result = dict(np.load(OUT/'tori.npz'))

# %% Resonances: tune plane and amplitude plane
plots.resonance_web(result, OUT/'resonance_web.png', method=METHOD)
Image(OUT/'resonance_web.png')

# %% Resonances, interpolated between the tori
plots.resonance_web(result, OUT/'resonance_web_interpolated.png', method=METHOD, interpolated=True)
Image(OUT/'resonance_web_interpolated.png')

# %% Resonances as lines, coloured by their relative power
plots.resonance_lines(result, OUT/'resonance_web_lines.png', method=METHOD)
Image(OUT/'resonance_web_lines.png')

# %% Resonance maps
plots4d.resonance_maps(result, OUT/'resonance_maps.png', method=METHOD)
Image(OUT/'resonance_maps.png')

# %% Resonance maps, interpolated between the tori
plots4d.resonance_maps(result, OUT/'resonance_maps_interpolated.png', method=METHOD, interpolated=True)
Image(OUT/'resonance_maps_interpolated.png')

# %% 2D spectra, HTML: open it in a browser
plots4d.spectra_2d(result, OUT/'spectra_2d.html', method=METHOD)

# %% Tori, HTML: open it in a browser
plots4d.tori_slider(result, OUT/'tori.html')
