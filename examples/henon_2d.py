# %% 2D Hénon map: 1000 tori by action and 1000 tori through (x, px) points. Run from examples/, cell by cell.
import sys; sys.path.insert(0, '..')                    # the repository
import numpy as np
import matplotlib.pyplot as plt
import xtrack as xt
from tori_functions import find_tori

# %% The line: one turn is the kick px += x^2 (thin sextupole) and a rotation by Q = 0.2071 (y stays at rest)
R = np.eye(6)
for i, q in ((0, .2071), (2, .28)):
    c, s = np.cos(2*np.pi*q), np.sin(2*np.pi*q)
    R[i:i+2, i:i+2] = [[c, s], [-s, c]]
line = xt.Line(elements=[xt.Multipole(knl=[0, 0, -2]), xt.FirstOrderTaylorMap(m1=R)], element_names=['kick', 'rot'])
line.particle_ref = xt.Particles(mass0=xt.PROTON_MASS_EV, q0=1, p0c=450e9)     # any reference: the map is in x, px

# %% Tori by action: 1000 tori on the x axis, amplitude r = sqrt(2 J) up to 0.37
r = .37*np.arange(1, 1001)/1000
by_action = find_tori(line, np.stack([r**2/2, 0*r], axis=1), 511, device=2, nemitt=None, um_limit=1e-6)

# %% Tori through points: 1000 points (x, px), uniform in the disk of radius 0.37
rng = np.random.default_rng(0)
a, phi = .37*np.sqrt(rng.uniform(size=1000)), rng.uniform(0, 2*np.pi, 1000)
points = np.stack([a*np.cos(phi), a*np.sin(phi)], axis=1)
by_point = find_tori(line, points, 511, device=2, nemitt=None, um_limit=1e-6, coordinates='points')

# %% Plots: the tori in (x, px) coloured by their tune, x = Re z and px = -Im z with z = sum_m c_m e^{i m theta};
# red x: not converged (at its action on the x axis, or at its point)
fig, axes = plt.subplots(1, 2, figsize=(13, 6), sharex=True, sharey=True, layout='constrained')
asked = (np.stack([r, 0*r], axis=1), points)
for ax, tori, start, title in zip(axes, (by_action, by_point), asked, ('by action', 'through points')):
    ok = tori['converged']
    B = tori['band'][0]
    z = tori['c'][ok, 0, :, 0]@np.exp(1j*np.outer(np.arange(-B, B+1), np.linspace(0, 2*np.pi, 513)))
    curves = ax.scatter(z.real, -z.imag, c=np.repeat(tori['Q'][ok, :1], 513, axis=1), s=.05, vmin=.201, vmax=.2071)
    ax.plot(*start[~ok].T, 'x', color='red')
    ax.set(aspect='equal', xlabel='x', title=f'{title}: {ok.sum()}/{len(ok)} converged, {tori["seconds"]:.0f} s')
axes[0].set_ylabel('px')
fig.colorbar(curves, ax=axes, label='Q', shrink=.8)
fig.savefig('henon_2d.png', dpi=150)
