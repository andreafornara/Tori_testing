# %% LHC at top energy: 1000 tori by action up to 6 sigma, a fan of 50 rays x 20 tori. Run from examples/, cell by cell.
# The first run on a GPU compiles the tracking kernel (about 15 min, 18 GB of memory), then reused from .cache/.
import sys; sys.path.insert(0, '..')                    # the repository
import re
import numpy as np
import matplotlib.pyplot as plt
import xtrack as xt
from tori_functions import find_tori, resonances

# %% The line: HL-LHC beam 1 at top energy, no errors; octupoles at OCTUPOLES, then the tunes and chromaticities
# matched back to (62.31, 60.32) and (5, 6) (about 40 s on the CPU)
OCTUPOLES = 200                                         # i_oct_b1 [A]
line = xt.Line.from_json('../lattices/lhc/lhc_top_b1_oct0.json')
line.vars['i_oct_b1'] = OCTUPOLES
line.match(method='4d', vary=xt.VaryList(['dqx.b1_op', 'dqy.b1_op', 'dqpx.b1_op', 'dqpy.b1_op'], step=1e-5),
           targets=[xt.Target('qx', 62.31, tol=1e-6), xt.Target('qy', 60.32, tol=1e-6),
                    xt.Target('dqx', 5., tol=1e-3), xt.Target('dqy', 6., tol=1e-3)])

# %% Tori by action: 50 rays from the x axis to the y axis, 20 tori per ray up to 6 sigma per plane, observed at
# bptdv.a4l1.b1; coordinates in beam sigmas of the normalized emittance 2.5 um
angle = np.radians(np.linspace(0, 90, 50))
ends = np.stack([np.cos(angle), np.sin(angle)], axis=1)
ends[0, 1] = ends[-1, 0] = 0                            # the axes exactly
r = 6*np.arange(1, 21)/20
J = ((r[None, :, None]*ends[:, None, :])**2/2).reshape(-1, 2)
tori = find_tori(line, J, 41, device=2, nemitt=2.5e-6, start='bptdv.a4l1.b1', um_limit=.5)

# %% Resonances: the lines nx Qx + ny Qy = p of order |nx| + |ny| <= 14 that cross the footprint, and on every torus
# their power (the harmonics (1, 0) +- n of x and (0, 1) +- n of y, relative to the linear harmonic)
res = resonances(tori, order=14)

# %% Plots: amplitudes and tunes, grey, with every torus near a line in the colour of that line (red x: not converged).
# The colour is measured on the spectrum of the torus: the harmonic of its strongest line over its largest nonlinear
# harmonic (1: the line is the main deformation of the torus). Right: the spectrum of x on the outermost torus of the
# diagonal
ok, r, Q = tori['converged'], tori['r'], tori['Q']
two = ok & np.all(r > 0, axis=1)                        # the tori with two angles (on an axis, a plane has no tune)
two &= np.all(res['power'] < 0, axis=1)                 # and both planes moving: no harmonic above the linear one
Bx, By = tori['band']
c = np.abs(tori['c'])                                   # c[torus, plane, Bx + m_x, By + m_y]
power = np.where(two[:, None], res['power'], -np.inf)   # (tori, lines); -inf: not a torus of both planes
strongest = power.argmax(axis=1)                        # the strongest line on every torus
with np.errstate(divide='ignore', invalid='ignore'):   # a plane at rest: 0 / 0
    nonlinear = c/np.stack([c[:, 0, Bx+1, By], c[:, 1, Bx, By+1]], axis=1)[..., None, None]   # relative to linear
nonlinear[:, 0, Bx+1, By] = nonlinear[:, 1, Bx, By+1] = 0  # the linear harmonics themselves are left out
deformation = np.log10(np.nanmax(nonlinear, axis=(1, 2, 3)))   # the largest nonlinear harmonic of the torus
alpha = np.clip(10**(power.max(axis=1)-deformation), 0, 1)
colour = [f'C{i}' for i in strongest[two]]
k = np.argmax(np.where(ok, r.min(axis=1), 0))
fig, ax = plt.subplots(1, 3, figsize=(18, 5.2), layout='constrained')
ax[0].scatter(*r[ok].T, s=8, c='0.8')
ax[0].scatter(*r[two].T, s=8, c=colour, alpha=alpha[two])
ax[0].plot(*r[~ok].T, 'x', color='red')
ax[0].set(aspect='equal', xlabel=r'$r_x$ [$\sigma$]', ylabel=r'$r_y$ [$\sigma$]',
          title=f'{OCTUPOLES} A: {ok.sum()}/{len(ok)} converged, {tori["seconds"]:.0f} s')
ax[1].scatter(*Q[two].T, s=8, c='0.8')
ax[1].scatter(*Q[two].T, s=8, c=colour, alpha=alpha[two])
ax[1].set(xlim=ax[1].get_xlim(), ylim=ax[1].get_ylim())  # the lines do not move the limits
for i, (nx, ny, p) in enumerate(res['lines']):
    xy = [(p/nx, 0), (p/nx, 1)] if ny == 0 else [(0, p/ny), (1, (p-nx)/ny)]
    name = re.sub(r'(?<!\d)1(?=Q)', '', f'{nx}Qx{ny:+d}Qy = {p}')         # 1Qx -> Qx
    ax[1].axline(*xy, lw=1.2, color=f'C{i}', label=name)
ax[1].legend(fontsize=8)
ax[1].set(xlabel='$Q_x$', ylabel='$Q_y$', title='tunes and resonance lines')
ax[1].xaxis.set_major_locator(plt.MaxNLocator(5))
fig.colorbar(ax[2].imshow(np.log10(c[k, 0]/c[k, 0].max()).T, origin='lower', extent=[-Bx-.5, Bx+.5, -By-.5, By+.5],
                          cmap='inferno', vmin=-14, vmax=0), ax=ax[2], label=r'$\log_{10} |c_m| / |c_{1,0}|$')
ax[2].set(xlabel='$m_x$', ylabel='$m_y$', title=rf'spectrum of x at r = ({r[k, 0]:.1f}, {r[k, 1]:.1f}) $\sigma$')
fig.savefig('lhc.png', dpi=150)
