# %% 4D Hénon map: 1000 tori by action, a fan of 50 rays x 20 tori. Run from examples/, cell by cell.
import sys; sys.path.insert(0, '..')                    # the repository
import re
from math import gcd
import numpy as np
import matplotlib.pyplot as plt
import xtrack as xt
from tori_functions import find_tori

# %% The line: one turn is the kick px += x^2 - y^2, py -= 2 x y (thin sextupole) and a rotation by Q = (0.2071, 0.28)
R = np.eye(6)
for i, q in ((0, .2071), (2, .28)):
    c, s = np.cos(2*np.pi*q), np.sin(2*np.pi*q)
    R[i:i+2, i:i+2] = [[c, s], [-s, c]]
line = xt.Line(elements=[xt.Multipole(knl=[0, 0, -2]), xt.FirstOrderTaylorMap(m1=R)], element_names=['kick', 'rot'])
line.particle_ref = xt.Particles(mass0=xt.PROTON_MASS_EV, q0=1, p0c=450e9)     # any reference: the map is in x, px

# %% Tori by action: 50 rays from the x axis to the y axis, 20 tori per ray up to r = sqrt(2 J) = 0.15 per plane
angle = np.radians(np.linspace(0, 90, 50))
ends = np.stack([np.cos(angle), np.sin(angle)], axis=1)
ends[0, 1] = ends[-1, 0] = 0                            # the axes exactly
r = .15*np.arange(1, 21)/20
J = ((r[None, :, None]*ends[:, None, :])**2/2).reshape(-1, 2)
tori = find_tori(line, J, 81, device=2, nemitt=None, um_limit=1e-6)

# %% Plots: amplitudes and tunes coloured by the resonances. The resonance lines nx Qx + ny Qy = p of order
# |nx| + |ny| <= 14 that cross the footprint; a line n drives the harmonics (1, 0) +- n of x and (0, 1) +- n of y: the
# colour is the largest of their powers relative to the linear harmonic (red x: not converged). Right: the spectrum of x
# on the outermost torus of the diagonal
ok, r, Q = tori['converged'], tori['r'], tori['Q']
two = ok & np.all(r > 0, axis=1)                        # the tori with two angles (on an axis, a plane has no tune)
lines = [(nx, ny, p) for nx in range(15) for ny in range(-14, 15) if 0 < nx+abs(ny) <= 14 and (nx, ny) > (0, 0)
         for p in range(int(np.ceil(np.min(Q[two]@[nx, ny]))), int(np.floor(np.max(Q[two]@[nx, ny])))+1)
         if gcd(gcd(nx, abs(ny)), abs(p)) == 1]
Bx, By = tori['band']
c = np.abs(tori['c'])                                   # c[torus, plane, Bx + m_x, By + m_y]
with np.errstate(divide='ignore', invalid='ignore'):    # a plane at rest has no harmonics
    power = np.log10(np.nanmax([c[:, a, Bx+e+s*nx, By+f+s*ny]/c[:, a, Bx+e, By+f]
                                for a, (e, f) in enumerate(((1, 0), (0, 1))) for nx, ny, p in lines for s in (1, -1)],
                               axis=0))
power = np.maximum(power, power[two].min())             # the tori on an axis feel none of these lines
k = np.argmax(np.where(ok, r.min(axis=1), 0))
fig, ax = plt.subplots(1, 3, figsize=(18, 5.2), layout='constrained')
dots = ax[0].scatter(*r[ok].T, c=power[ok], s=8, cmap='plasma')
ax[0].plot(*r[~ok].T, 'x', color='red')
ax[0].set(aspect='equal', xlabel='$r_x$', ylabel='$r_y$',
          title=f'{ok.sum()}/{len(ok)} converged, {tori["seconds"]:.0f} s')
ax[1].scatter(*Q[two].T, c=power[two], s=8, cmap='plasma', norm=dots.norm)
ax[1].set(xlim=ax[1].get_xlim(), ylim=ax[1].get_ylim())  # the lines do not move the limits
for nx, ny, p in lines:
    xy = [(p/nx, 0), (p/nx, 1)] if ny == 0 else [(0, p/ny), (1, (p-nx)/ny)]
    name = re.sub(r'(?<!\d)1(?=Q)', '', f'{nx}Qx{ny:+d}Qy = {p}')         # 1Qx -> Qx
    ax[1].axline(*xy, lw=1.2, color=f'C{len(ax[1].lines)}', label=name)
ax[1].legend(fontsize=8)
ax[1].set(xlabel='$Q_x$', ylabel='$Q_y$', title='tunes and resonance lines')
ax[1].xaxis.set_major_locator(plt.MaxNLocator(5))
fig.colorbar(dots, ax=ax[1], label=r'$\log_{10}$ power of the resonant harmonics')
fig.colorbar(ax[2].imshow(np.log10(c[k, 0]/c[k, 0].max()).T, origin='lower', extent=[-Bx-.5, Bx+.5, -By-.5, By+.5],
                          cmap='plasma', vmin=-16, vmax=0), ax=ax[2], label=r'$\log_{10} |c_m| / |c_{1,0}|$')
ax[2].set(xlabel='$m_x$', ylabel='$m_y$', title=f'spectrum of x at r = ({r[k, 0]:.3f}, {r[k, 1]:.3f})')
fig.savefig('henon_4d.png', dpi=150)
