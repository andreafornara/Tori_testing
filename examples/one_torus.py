"""A few tori at chosen actions or through chosen points (find_tori), here on the 4D Hénon map: tunes and shape.
Run it whole (python examples/one_torus.py) or cell by cell (# %%). Change only the Settings cell."""

# %% Settings
LINE = 'lattices/henon/henon_4d_q0.2071_0.28.json'  # the line, from the repository folder
START = None                                    # the element where the tori are observed (None: start of the line)
GPU = 2                                         # GPU number, as in nvidia-smi
EMITTANCE = None                                # None: unit coordinates (Hénon); a number: beam sigmas of this emittance [m]

COORDINATES = 'actions'                         # 'actions': GRID holds (Jx, Jy) of every torus, J = r^2 / 2 (Jy = 0: a
                                                # torus on the x axis); 'points': (x, px, y, py), the torus through it
GRID = [[4e-3, 2e-3],
        [6e-3, 0.]]
HARMONICS = 81                                  # harmonics per plane (odd): |m| <= 40
LIMIT = 1e-6                                    # converged when a Newton step moves the torus by less than this [um]
                                                # (unit coordinates count as metres: a step of 1e-12)

# %% Paths and imports
import sys
from pathlib import Path
here = Path(__file__).resolve().parent if '__file__' in globals() else Path.cwd()
REPO = next(p for p in [here, *here.parents] if (p/'tori_functions').is_dir())
sys.path.insert(0, str(REPO))
import numpy as np
import matplotlib.pyplot as plt
from IPython.display import Image
from tori_functions import load, find_tori

OUT = REPO/'results'/'one_torus'
OUT.mkdir(parents=True, exist_ok=True)

# %% Load the line
line = load(REPO/LINE, device=GPU, nemitt=EMITTANCE, start=START)

# %% Find the tori
result = find_tori(line, GRID, HARMONICS, um_limit=LIMIT, coordinates=COORDINATES)
for J, Q, converged, steps in zip(result['J'], result['Q'], result['converged'], result['steps']):
    print(f'J = {J}: Q = {Q}, converged {converged} in {steps} Newton steps')

# %% The tori in phase space, rebuilt from their spectra: z_a(theta) = sum_m c[a, m] e^{i m.theta}, x_a = Re z_a,
#    p_a = -Im z_a
theta = 2*np.pi*np.arange(256)/256                            # 256 x 256 angles
fig, axes = plt.subplots(1, 2, figsize=(10, 4.6), layout='constrained')
for t, c in enumerate(result['c']):
    B = np.array(c.shape[-2:])//2
    ex = np.exp(1j*np.outer(theta, np.arange(-B[0], B[0]+1)))   # e^{i m_x theta_x}
    ey = np.exp(1j*np.outer(theta, np.arange(-B[1], B[1]+1)))
    for a, ax in enumerate(axes):
        z = ex@c[a]@ey.T                                          # (theta_x, theta_y)
        ax.plot(z.real.ravel(), -z.imag.ravel(), ',', alpha=.3, color=f'C{t}')
        ax.plot([], [], 'o', color=f'C{t}', label=f'J = {result["J"][t]}')
for ax, plane in zip(axes, 'xy'):
    ax.set(xlabel=f'${plane}$', ylabel=f'$p_{plane}$', aspect='equal')
if COORDINATES == 'points':                                   # the given points
    for a, ax in enumerate(axes):
        ax.plot(result['point'][:, 2*a], result['point'][:, 2*a+1], 'kx', ms=8)
axes[0].legend(frameon=False)
fig.savefig(OUT/'tori.png', dpi=110)
plt.close(fig)
Image(OUT/'tori.png')
