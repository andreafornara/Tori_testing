"""Invariant tori of the LHC at top energy: 1000 tori up to 6 sigma, their spectra and resonances.
Run it whole (python examples/lhc.py) or cell by cell (# %%). Change only the Settings cell."""

# %% Settings
LINE = 'lattices/lhc/lhc_top_b1_oct0.json'      # the line, from the repository folder (other octupole currents:
                                                # lattices/lhc/set_octupoles.py)
START = 'bptdv.a4l1.b1'                         # the element where the tori are observed (None: start of the line)
GPU = 2                                         # GPU number, as in nvidia-smi
EMITTANCE = 2.5e-6                              # normalized emittance [m]: the coordinates are in beam sigmas

RAYS = 50                                       # rays from the x axis to the y axis
TORI_PER_RAY = 20                               # tori per ray, equally spaced in amplitude r = sqrt(2 J)
SIGMA = 6                                       # largest amplitude per plane [sigma]
HARMONICS = 41                                  # harmonics per plane (odd): |m| <= 20
LIMIT = .5                                      # converged when a Newton step moves the torus by less than this [um]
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

OUT = REPO/'results'/f'{Path(LINE).stem}_{SIGMA}sigma'
OUT.mkdir(parents=True, exist_ok=True)

# %% Load the line (the first run on a GPU compiles the tracking kernel: about 15 min, then cached)
line = load(REPO/LINE, device=GPU, nemitt=EMITTANCE, start=START)

# %% Find the tori and save them
# the grid: RAYS rays (rows) from the x axis to the y axis, TORI_PER_RAY tori on each, actions (Jx, Jy) = r^2 / 2
phi = np.radians(np.linspace(0, 90, RAYS))
ends = np.stack([np.cos(phi), np.sin(phi)], axis=1)
ends[0, 1] = ends[-1, 0] = 0                                          # the axes exactly
r = SIGMA*np.arange(1, TORI_PER_RAY+1)/TORI_PER_RAY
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
