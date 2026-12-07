"""Single invariant tori of a map, from circles, and their spectra. No foliation: every torus on its own.

    result = find_tori(line, grid, n_frequencies, device=2, nemitt=2.5e-6, start=None, um_limit=0.5,
                       coordinates='actions')

line: an xt.Line, turned into its one-turn map by load (line.py): on GPU `device`, in beam sigmas of the normalized
emittance nemitt [m] (None: unit coordinates, the Henon lines), observed at the element `start`.
grid: one torus per entry of its last axis,
    coordinates='actions'   (Jx, Jy): the torus at these actions
    coordinates='points'    (x, px) or (x, px, y, py): the torus through this point, x = Re z_x(0), px = -Im z_x(0)
                            (same in y), in the coordinates of the map; result['J'] is the action found
One torus: grid = [Jx, Jy]; any number: an array (tori, 2 or 4), in any order. The twist (how the tunes change with
the actions) comes from the nearest tori of the grid (nearest_pairs), at no extra cost; a torus without two neighbours
in independent directions takes it from the map (a few more map calls per step). Tori of the same angle
atan(r_y / r_x) form a ray (result['ray']).

Every torus starts from the circle of the linear map at its actions (through its point) and is solved by the Newton
of solve.py (newton_step.py, fourier.py), all tori of a group in one batch. The groups:
    two_angles  J_x > 0 and J_y > 0, on N x N angles
    x_axis      J_y = 0: one angle, y at rest, on N angles
    y_axis      J_x = 0: one angle, solved as an x_axis torus of the map with the planes x and y exchanged
Its spectrum is c[a, B_x + m_x, B_y + m_y] of z_a = x_a - i px_a, |m| <= B = n_frequencies // 2; the grid has
N = 3 B + 1 angles per plane (harmonics beyond B are cut at every step). A torus is converged when a Newton step moves
it by less than `um_limit` micrometres (sqrt(dx^2 + dy^2), largest over the angles). The tori not converged start once
more from the nearest converged torus (retry); a torus that still does not converge keeps its last torus and stays
converged = False.

A torus that does not converge tells which resonance stopped it (record): the map is applied once to the torus, and the
error of every harmonic, divided by its small divisor, is the largest on the harmonics linear harmonic +- n of a line
n.Q = p.
"""
import time
from math import gcd
import numpy as np
from scipy.spatial import cKDTree
from . import solve
from .line import load
from .fourier import coefficients, shift, action
from .newton_step import set_actions_and_origins, origins

RESONANCE = 1e-5                # harmonics with |1 - e^{2 pi i m.Q}| below this are not corrected (tracked lattice)
RESONANCE_ROUNDOFF = 1e-3       # the same for a map exact to double precision (the Henon lines): with 1e-8 the tori
                                # near high-order lines (4D) do not converge; 1e-3 leaves their resonant harmonics
                                # less accurate (relative power up to 1e-11)
STEPS = 60                      # most Newton steps


def find_tori(line, grid, n_frequencies, device=2, nemitt=2.5e-6, start=None, um_limit=.5, coordinates='actions',
              log=print):
    """The tori of the grid (see the top of this file) and their spectra, a dict of arrays (np.savez(path, **result)):
        J, r      (tori, 2) actions and amplitudes sqrt(2J) (sigma)
        ray, phi  (tori,) the ray of every torus (-1: none, points) and its angle atan(r_y / r_x) in degrees
        Q         (tori, 2) tunes (NaN for a plane at rest)
        c         (tori, 2, 2B_x+1, 2B_y+1) spectra of z_x and z_y; band = (B_x, B_y)
        converged (tori,) the last Newton step moved the torus by less than um_limit
        last_step_um, steps   the size of that last step [um] and the number of steps
        residual  (tori,) the largest invariance error |M(K) - K(theta + 2 pi Q)| over the angles (map units); for a
                  converged torus the error before its last step (not tracked again), so about the size of that step
        point     (tori, 4) the points (coordinates='points')
        angles    angles per plane of the grid; seconds: the time taken; map_points: the points tracked
    and, for the tori not converged: failed, error, lost, failed_line, distance (see record).

    um_limit: the coordinates of a line without emittance (nemitt=None, the Henon lines) count as metres,
    1 um = 1e-6."""
    assert n_frequencies % 2 == 1, 'n_frequencies must be odd'
    assert coordinates in ('actions', 'points'), "coordinates: 'actions' or 'points'"
    grid = np.asarray(grid, dtype=float)
    flat = grid.reshape(-1, grid.shape[-1])
    ray, point = np.full(len(flat), -1), None
    if coordinates == 'points':
        point = np.pad(flat, ((0, 0), (0, 4-flat.shape[1])))
        J = np.stack([point[:, 0]**2+point[:, 1]**2, point[:, 2]**2+point[:, 3]**2], axis=1)/2
    else:
        J = flat
        phi = np.round(np.degrees(np.arctan2(np.sqrt(J[:, 1]), np.sqrt(J[:, 0]))), 6)
        _, ray, count = np.unique(phi, return_inverse=True, return_counts=True)
        ray = np.where(count[ray] > 1, ray, -1)                             # a ray: two tori or more
    return solved(load(line, device, nemitt, start, log), np.sqrt(2*J), ray, n_frequencies//2, um_limit, log, point)


def solved(the_map, r, ray, B, limit, log, point=None):
    """The result of find_tori: the tori of amplitudes r (tori, 2), group by group (two_angles, x_axis, y_axis),
    harmonics up to B. point (tori, 4): the tori through these points (r: the first guess)."""
    J = r*r/2
    band = [B if np.any(r[:, a] > 0) else 0 for a in range(2)]          # no angle in a plane: only m = 0
    result = dict(J=J, r=r, ray=ray, phi=np.degrees(np.arctan2(r[:, 1], r[:, 0])), Q=np.full((len(J), 2), np.nan),
                  c=np.zeros((len(J), 2, 2*band[0]+1, 2*band[1]+1), complex), residual=np.full(len(J), np.inf),
                  converged=np.zeros(len(J), bool), last_step_um=np.full(len(J), np.nan), steps=np.zeros(len(J), int),
                  band=np.array(band), angles=3*B+1, limit_um=limit, noise=the_map.noise,
                  tunes0=the_map.tunes, unit='sigma' if the_map.info['nemitt'] else '')
    solve.use_gpu(the_map.device)
    clock = time.perf_counter()
    groups = dict(two_angles=np.flatnonzero((J[:, 0] > 0) & (J[:, 1] > 0)),
                  x_axis=np.flatnonzero((J[:, 0] > 0) & (J[:, 1] == 0)),
                  y_axis=np.flatnonzero((J[:, 0] == 0) & (J[:, 1] > 0)))
    points = 0
    for name, g in groups.items():
        if len(g):
            points += solve_group(the_map, result, name, g, B, limit, log, point)
    if point is not None:
        points += off_axis(the_map, result, point, B, limit, log)
        result['point'], result['r'] = point, np.sqrt(2*np.maximum(result['J'], 0))     # the actions found
        result['phi'] = np.degrees(np.arctan2(result['r'][:, 1], result['r'][:, 0]))
    result['seconds'] = time.perf_counter()-clock
    result['map_points'] = points
    log(f'{len(J)} tori ({result["converged"].sum()} converged) on {3*B+1} angles per plane in '
        f'{result["seconds"]:.0f} s, {points/1e6:.1f} M map points')
    clock = time.perf_counter()
    record(the_map, result)
    result['record_seconds'] = time.perf_counter()-clock
    return result


def off_axis(the_map, result, point, B, limit, log):
    """Points on an axis missed by more than limit [um] by their torus with one angle, whose plane at rest is driven
    (Henon 4D on the y axis: px += -y^2). They lie on a torus with two angles: solved again as such, from the torus with
    one angle plus, in its plane at rest, the circle through the point. Returns the number of map points used."""
    z0 = result['c'].sum(axis=(2, 3))                                   # z(0) of every torus
    miss = point-np.stack([z0[:, 0].real, -z0[:, 0].imag, z0[:, 1].real, -z0[:, 1].imag], axis=1)
    xy = 1e6*the_map.info['scale']*np.array(the_map.info['W'])[[0, 2]]
    miss_um = np.hypot(*(xy@miss.T))
    axis = (result['J'][:, 0] == 0) | (result['J'][:, 1] == 0)
    redo = np.flatnonzero(axis & result['converged'] & (miss_um > limit))
    if not len(redo):
        return 0
    b = result['band']                                                  # room for the harmonics of both planes
    result['c'] = np.pad(result['c'], ((0, 0), (0, 0), (B-b[0], B-b[0]), (B-b[1], B-b[1])))
    result['band'] = np.array([B, B])
    rest = np.where(result['J'][redo, 1] == 0, 1, 0)                    # the plane at rest of each torus
    c = result['c'][redo].copy()
    zmiss = miss[redo, 2*rest]-1j*miss[redo, 2*rest+1]
    c[rest == 1, 1, B, B+1] += zmiss[rest == 1]
    c[rest == 0, 0, B+1, B] += zmiss[rest == 0]
    Q = result['Q'][redo].copy()
    Q[np.isnan(Q)] = np.array(the_map.tunes)[rest]
    result['J'][redo, rest] = np.abs(zmiss)**2/2
    points = solve_group(the_map, result, 'two_angles', redo, B, limit, log, point, start=(c, Q), alone=True)
    log(f'{len(redo)} points on an axis missed by their torus with one angle (up to {miss_um[redo].max():.2g} um): '
        f'again with two angles, {result["converged"][redo].sum()} converged')
    return points


def nearest_pairs(r, across=True, candidates=64):
    """The neighbours of the tori, from their amplitudes r (tori, 2), for the twist: pairs (tori, 2, 2),
    pairs[t, d] = (minus, plus) in two directions d. Direction 0: plus is the nearest other torus. Direction 1: the
    torus of smallest distance / |sin(angle to direction 0)|, at least 30 deg away. minus: the nearest torus on the
    opposite side (within 30 deg, at most 3 times farther), else t itself. Tori at the same r (the same torus) are not
    neighbours; of these, the first one stands for all. -1: no neighbour (or, across, all tori along one line), the
    twist from the map. across=False (tori with one angle, only the twist along direction 0 is used): direction 1 is
    the torus itself. The neighbours are searched among the `candidates` nearest amplitudes (k-d tree)."""
    n = len(r)
    pairs = np.full((n, 2, 2), -1)
    # the distinct amplitudes, in the order of their first torus (equal distances go to the lowest torus)
    _, first, same = np.unique(np.round(r/np.abs(r).max(), 9), axis=0, return_index=True, return_inverse=True)
    order = np.argsort(first)
    first, same = first[order], np.argsort(order)[same.ravel()]        # same[t]: the amplitude of torus t
    R = r[first]
    m = len(R)
    if m < 2:
        return pairs
    a = np.arange(m)
    near = np.sort(cKDTree(R).query(R, k=min(m, candidates))[1], axis=1)   # (amplitudes, k), in index order
    D = R[near]-R[:, None]                                              # (amplitudes, k, 2)
    dist = np.hypot(D[..., 0], D[..., 1])
    dist[dist < 1e-9*np.abs(r).max()] = np.inf                          # itself (and the same, rounded apart)
    u = D/np.where(np.isfinite(dist), dist, 1)[..., None]               # unit directions

    def nearest(allowed):
        """Place (among the candidates) of the nearest allowed amplitude, and whether there is one."""
        d = np.where(allowed, dist, np.inf)
        k = np.argmin(d, axis=1)
        return k, np.isfinite(d[a, k])

    P = np.full((m, 2, 2), -2)                                          # -2: the torus itself
    plus0, found = nearest(True)
    cos0 = np.einsum('tnk,tk->tn', u, u[a, plus0])
    directions = [(0, plus0, cos0)]
    if across:
        sin = np.sqrt(np.maximum(1-cos0**2, 0))
        score = np.where(sin > .5, dist/np.maximum(sin, .5), np.inf)    # distance / |sin|: near, across direction 0
        plus1 = np.argmin(score, axis=1)
        found &= np.isfinite(score[a, plus1])
        directions.append((1, plus1, np.einsum('tnk,tk->tn', u, u[a, plus1])))
    for d, plus, cos in directions:
        minus, side = nearest((cos < -np.cos(np.radians(30))) & (dist < 3*dist[a, plus][:, None]))
        P[:, d, 1] = first[near[a, plus]]
        P[:, d, 0] = np.where(side, first[near[a, minus]], -2)
    P[~found] = -1
    pairs = P[same]                                                     # back to the tori
    itself = np.arange(n)[:, None, None]+0*pairs
    return np.where(pairs == -2, itself, pairs)


def swap(K):
    """The planes x and y exchanged: coordinates (y, py, x, px)."""
    return K[:, [2, 3, 0, 1]]


def solve_group(the_map, result, name, g, B, limit, log, point=None, start=None, alone=False):
    """Solve the tori g of one group (two_angles, x_axis or y_axis), retry the ones not converged, and fill the result.
    point: the tori through these points (all tori). start: spectra and tunes (c, Q) of the tori g to start from
    (None: circles). alone: the twist from the map, not from the nearest tori. Returns the number of map points used."""
    cp = solve.np
    N = 3*B+1                                                   # angles per plane
    J = result['J'][g]
    P = None if point is None else cp.asarray(point[g][:, [2, 3, 0, 1]] if name == 'y_axis' else point[g])
    if name == 'y_axis':                                        # an x axis torus of the swapped map
        J = np.ascontiguousarray(J[:, ::-1])
    W = np.array(the_map.info['W'])
    xy = cp.asarray(1e6*the_map.info['scale']*W[[0, 2]])       # (x, y) [um] of the normalized coordinates
    tracked = [0]                                               # map points used

    def one_turn(K):
        """M(K), K (tori, 4, Nx, Ny)."""
        tracked[0] += K.shape[0]*K.shape[-2]*K.shape[-1]
        if name == 'y_axis':
            x, px, y, py = swap(K).transpose(1, 0, 2, 3)
            return swap(cp.stack(the_map.one_turn(x, px, y, py), axis=1))
        return cp.stack(the_map.one_turn(K[:, 0], K[:, 1], K[:, 2], K[:, 3]), axis=1)

    def micrometres(dK):
        """The largest sqrt(dx^2 + dy^2) [um] over the angles, per torus."""
        if name == 'y_axis':
            dK = swap(dK)
        d = cp.tensordot(xy, dK, axes=([1], [1]))               # (2, tori, Nx, Ny)
        return cp.max(cp.hypot(d[0], d[1]).reshape(len(dK), -1), axis=1)

    # start: the circles and their tunes; with one angle the y plane at rest keeps its linear tune. Every torus has
    # its angle origins at zero; a point is at the angles phi0 of its torus (on a circle: the phases of x - i px and
    # y - i py)
    Ny = N if name == 'two_angles' else 1
    phi0 = None
    if start is None:
        K0 = solve.circle(cp.asarray(J), N, Ny)
        if P is not None:
            phi0 = cp.angle(P[:, [0, 2]]-1j*P[:, [1, 3]])
        Q0 = solve.circle_tunes(one_turn, K0)
        if Ny == 1:
            Q0[:, 1] = the_map.tunes[0] if name == 'y_axis' else the_map.tunes[1]
    else:                                                       # the given spectra on the N x Ny grid
        c, Q0 = start
        m = np.arange(-B, B+1) % N
        F = np.zeros((len(c), 2, N, Ny), complex)
        F[:, :, m[:, None], m[None, :]] = c
        z = np.fft.ifft2(F)*N*Ny
        K0 = cp.asarray(np.stack([z[:, 0].real, -z[:, 0].imag, z[:, 1].real, -z[:, 1].imag], axis=1))
        Q0 = cp.asarray(Q0)
        if P is not None:                                       # the point at angle 0: origins to zero
            phi0 = origins(K0)
            K0 = set_actions_and_origins(K0, cp.asarray(J))
    local = nearest_pairs(np.sqrt(2*J), across=name == 'two_angles')
    local = None if alone or np.all(local < 0) else cp.asarray(local)      # None: the twist from the map
    resonance = RESONANCE_ROUNDOFF if the_map.noise < 1e-14 else RESONANCE

    def run(start, phi, J, E=None, frozen=None):
        return solve.solve(one_turn, cp.asarray(J), N, B, local, micrometres, limit, resonance=resonance,
                           steps=STEPS, start=start, E=E, frozen=frozen, point=P, phi=phi)

    K, Q, E, converged, last, steps, phi = run((K0, Q0), phi0, J)

    # retry: the tori not converged once more, from the nearest converged torus (actions set again); the converged
    # ones frozen, neighbours for the twist
    ok = solve.to_host(converged)
    failed = np.flatnonzero(~ok)
    if len(failed) and ok.any():
        good = np.flatnonzero(ok)
        r = np.sqrt(2*J)
        nearest = good[np.argmin(np.linalg.norm(r[good][None]-r[failed][:, None], axis=2), axis=1)]
        f, n = cp.asarray(failed), cp.asarray(nearest)
        K0, Q0, J0, phi0 = K.copy(), Q.copy(), J.copy(), None if P is None else phi.copy()
        Q0[f] = Q[n]
        if P is None:
            K0[f] = set_actions_and_origins(K[n], cp.asarray(J[failed]))
        else:                                                   # the nearest torus as it is, with its actions; the
            K0[f] = K[n]                                        # point at its grid point nearest to the point
            J0[failed] = solve.to_host(action(K[n]))
            distance = cp.sum((K[n]-P[f][:, :, None, None])**2, axis=1).reshape(len(failed), -1)
            i, j = cp.unravel_index(cp.argmin(distance, axis=1), K.shape[-2:])
            phi0[f] = 2*np.pi*cp.stack([i/K.shape[-2], j/K.shape[-1]], axis=1)
        K2, Q2, E2, converged2, last2, steps2, phi2 = run((K0, Q0), phi0, J0, E, cp.asarray(ok))
        K[f], Q[f], E[f], converged[f], last[f], steps[f] = K2[f], Q2[f], E2[f], converged2[f], last2[f], steps2[f]
        if P is not None:
            phi[f] = phi2[f]
        log(f'{name}: {len(failed)} tori not converged, again from the nearest converged torus: '
            f'{int(solve.to_host(converged2)[failed].sum())} converged')

    # the result, in the planes of the map; through points: the angles moved so that K(0) = point
    if P is not None:
        K = shift(K, phi/(2*np.pi))
    if name == 'y_axis':
        K = swap(K).transpose(0, 1, 3, 2)                       # the angle back to theta_y
        Q = Q[:, ::-1].copy()
        Q[:, 0] = cp.nan
    elif name == 'x_axis':
        Q[:, 1] = cp.nan
    if P is not None:                                           # the actions of the tori found
        result['J'][g] = solve.to_host(action(K))
    residual = solve.to_host(cp.abs(E).reshape(len(E), -1).max(axis=1))
    residual[~np.isfinite(residual)] = np.inf
    Q, c = solve.to_host(Q), spectra(K, result['band'])
    # Safety: tunes outside [-1, 2] are not tunes (a diverged Newton). Such a torus gets NaN tunes and spectrum: huge
    # numbers there would spoil whatever uses the spectra.
    angle = ~np.isnan(Q)                                        # the planes with an angle (NaN: plane at rest)
    garbage = np.any(angle & ~((Q > -1) & (Q < 2)), axis=1) | ~np.all(np.isfinite(c), axis=(1, 2, 3))
    Q[garbage], c[garbage], residual[garbage] = np.nan, np.nan, np.inf
    result['Q'][g] = Q
    result['c'][g] = c
    result['residual'][g] = residual
    result['converged'][g] = solve.to_host(converged)
    result['last_step_um'][g] = solve.to_host(last)
    result['steps'][g] = solve.to_host(steps)
    return tracked[0]


def spectra(K, band):
    """c (tori, 2, 2 band_x + 1, 2 band_y + 1): the Fourier coefficients c[t, a, band_x + m_x, band_y + m_y] of
    z_a = x_a - i px_a, |m_a| <= band_a; zero where the grid has no such harmonic (one angle)."""
    cx, cy = coefficients(K)
    cx, cy = solve.to_host(cx), solve.to_host(cy)
    Nx, Ny = K.shape[-2], K.shape[-1]
    bx, by = min(band[0], (Nx-1)//2), min(band[1], (Ny-1)//2)  # the harmonics the grid has
    mx, my = np.arange(-bx, bx+1), np.arange(-by, by+1)
    rows, columns = np.ix_(mx % Nx, my % Ny)                    # their FFT bins
    c = np.zeros((len(K), 2, 2*band[0]+1, 2*band[1]+1), complex)
    c[:, 0, band[0]-bx:band[0]+bx+1, band[1]-by:band[1]+by+1] = cx[:, rows, columns]
    c[:, 1, band[0]-bx:band[0]+bx+1, band[1]-by:band[1]+by+1] = cy[:, rows, columns]
    return c


def error_spectra(the_map, c, Q, points):
    """The invariance error of the tori (c, Q), harmonic by harmonic: the map is applied once on `points` angles per plane,
    E[t, a, B + m_x, B + m_y] = spectrum of (z_a after the map) - c[t, a, m] exp(2 pi i m.Q).
    A lost particle counts as no error at its point. Returns E and the number of points lost of every torus."""
    B = c.shape[-1]//2
    m = np.arange(-B, B+1)
    index = (slice(None), slice(None))+np.ix_(m % points, m % points)
    F = np.zeros((len(c), 2, points, points), complex)
    F[index] = c
    z = np.fft.ifftn(F, axes=(2, 3))*points**2                               # the torus on the grid of angles
    x, px, y, py = map(solve.to_host, the_map.one_turn(z[:, 0].real, -z[:, 0].imag, z[:, 1].real, -z[:, 1].imag))
    image = np.stack([x-1j*px, y-1j*py], axis=1)
    F[index] = c*np.exp(2j*np.pi*(Q[:, 0, None, None]*m[None, :, None]+Q[:, 1, None, None]*m[None, None, :]))[:, None]
    error = image-np.fft.ifftn(F, axes=(2, 3))*points**2                     # after the map - rotated by the tunes
    lost = np.isnan(error)
    error[lost] = 0
    return (np.fft.fftn(error, axes=(2, 3))/points**2)[index], lost.sum(axis=(1, 2, 3))//2


def named_line(Q, E):
    """The line (n_x, n_y, p) that a torus not converged names: of all the lines n.Q = p with the four harmonics
    linear harmonic +- n inside the band, the one with the largest error / small divisor on these four."""
    B = E.shape[-1]//2
    m = np.arange(-B, B+1)
    mx, my = np.meshgrid(m, m, indexing='ij')
    vx, vy = np.stack([mx-1, mx]), np.stack([my, my-1])                     # m - the linear harmonic
    divisor = 2*np.abs(np.sin(np.pi*(vx*Q[0]+vy*Q[1])))
    divisor[(vx == 0) & (vy == 0)] = np.inf
    far = np.abs(mx)+np.abs(my) >= B+8                                       # the far corner of the band: only noise
    size = np.abs(E)/divisor
    size[np.abs(E) < 5*np.median(np.abs(E)[:, far])] = 0                     # an error at the noise level says nothing
    best, line = -1., None
    for nx in range(B):
        for ny in range(-B+1, B):
            p = int(np.round(nx*Q[0]+ny*Q[1]))
            if (nx > 0 or ny > 0) and gcd(gcd(nx, abs(ny)), abs(p)) == 1:
                score = sum(size[a, B+e[0]+s*nx, B+e[1]+s*ny]**2 for a, e in enumerate(((1, 0), (0, 1))) for s in (1, -1))
                if score > best:
                    best, line = score, (nx, ny, p)
    return line


def record(the_map, result):
    """What the tori not converged (with two angles) tell, added to the result:
        failed    (k,) the tori                         error        (k, 2, 2B+1, 2B+1) their invariance error (error_spectra)
        lost      (k,) points with a lost particle      failed_line  (k, 3) the line (n_x, n_y, p) they name (named_line)
        distance  (k,) n.Q - p of the line"""
    usable = np.all(result['J'] > 0, axis=1) & np.all(np.isfinite(result['Q']), axis=1) & \
        np.all(np.isfinite(result['c']), axis=(1, 2, 3))
    failed = np.flatnonzero(~result['converged'] & usable)
    B = result['c'].shape[-1]//2
    result.update(failed=failed, error=np.zeros((0, 2, 2*B+1, 2*B+1), complex), lost=np.zeros(0, int),
                  failed_line=np.zeros((0, 3), int), distance=np.zeros(0))
    if len(failed):
        points = 2*(2*B+1)+1                                    # 2 x the harmonics of the band, odd
        result['error'], result['lost'] = error_spectra(the_map, result['c'][failed], result['Q'][failed], points)
        result['failed_line'] = np.array([named_line(Q, E) for Q, E in zip(result['Q'][failed], result['error'])])
        result['distance'] = np.sum(result['Q'][failed]*result['failed_line'][:, :2], axis=1)-result['failed_line'][:, 2]
