"""Newton for the invariant tori of a 4D symplectic map M of (x, px, y, py), all tori at once.

K[torus, coordinate, i, j] is the point at theta = 2 pi (i / Nx, j / Ny), coordinate = x, px, y, py. A torus with
tunes Q is invariant when M(K(theta)) = K(theta + 2 pi Q). It is converged when a step moves it by less than
limit (e.g. 0.5 um). A torus with the y plane at rest has one angle: Ny = 1 (see newton_step.py).

All map calls are in this file. The step itself is in newton_step.py, the Fourier operations in fourier.py.

GPU:
    use_gpu, to_host              move arrays to and from the GPU
Start:
    circle, circle_tunes          circles and their tunes
The map:
    error                         E = M(K(theta)) - K(theta + 2 pi Q)
    map_twist                     the twist by finite differences of the map, for tori without neighbours
Pieces of the loop:
    initial_tori                  start
    update_error                  error of some of the tori (one map call)
    newton_update                 one step (no map call, unless the twist comes from the map)
The loop:
    solve                         the Newton loop
"""
import numpy
from . import fourier
from . import newton_step
from .fourier import shift, cut
from .newton_step import frame, twist, neighbour_twist, step, set_actions_and_origins, set_point
np = numpy                                  # numpy, or cupy after use_gpu
POINTS = 4_000_000                          # grid points per Newton update (GPU memory): more tori go in parts
STEP = 1e-4                                 # map_twist: the change of action, relative to Jx + Jy


# ------------------------------ GPU ---------------------------------------------------------------------------------

def use_gpu(device):
    """Run fourier.py, newton_step.py and this file with cupy on GPU `device`."""
    global np
    import cupy
    cupy.cuda.Device(device).use()
    np = cupy                               # in this file
    fourier.np = cupy                       # and in the other two
    newton_step.np = cupy


def to_host(a):
    """numpy copy of an array, from the GPU if needed."""
    return a.get() if hasattr(a, 'get') else numpy.asarray(a)


# ------------------------------ start: circles and their tunes ------------------------------------------------------

def circle(J, Nx, Ny):
    """Circles of actions J (tori, 2) on an Nx x Ny grid: x - i px = sqrt(2 Jx) e^{i theta_x},
    y - i py = sqrt(2 Jy) e^{i theta_y}. Ny = 1 (one angle) for Jy = 0."""
    theta_x, theta_y = np.meshgrid(2*np.pi*np.arange(Nx)/Nx, 2*np.pi*np.arange(Ny)/Ny, indexing='ij')
    # One radius per torus, shape (tori,). reshape(-1, 1, 1) makes it (tori, 1, 1): -1 keeps the tori, the two 1s
    # are empty axes for the two angles. Then rx*cos(theta_x), with theta_x (Nx, Ny), repeats each radius over the
    # whole grid of angles and gives (tori, Nx, Ny).
    rx = np.sqrt(2*J[:, 0]).reshape(-1, 1, 1)
    ry = np.sqrt(2*J[:, 1]).reshape(-1, 1, 1)
    K = np.empty((len(J), 4, Nx, Ny))
    K[:, 0] = rx*np.cos(theta_x)                        # x
    K[:, 1] = -rx*np.sin(theta_x)                       # px
    K[:, 2] = ry*np.cos(theta_y)                        # y
    K[:, 3] = -ry*np.sin(theta_y)                       # py
    return K


def circle_tunes(one_turn, K):
    """Tunes (tori, 2) of the circles K: mean phase advance of x - i px and y - i py. One map call.

    On a circle x - i px = r e^{i theta_x}; one turn of the linear map turns it by e^{2 pi i Qx}.
    A plane at rest (r = 0) gets NaN."""
    image = one_turn(K)                                         # one map call
    x, px, y, py = K[:, 0], K[:, 1], K[:, 2], K[:, 3]           # before the turn
    x1, px1, y1, py1 = image[:, 0], image[:, 1], image[:, 2], image[:, 3]   # after the turn
    advance_x = np.angle((x1-1j*px1)/(x-1j*px))                 # phase advance in x at each point
    advance_y = np.angle((y1-1j*py1)/(y-1j*py))
    Qx = np.mean(advance_x, axis=(1, 2))/(2*np.pi) % 1
    Qy = np.mean(advance_y, axis=(1, 2))/(2*np.pi) % 1
    return np.column_stack([Qx, Qy])


# ------------------------------ the map: error of a torus -----------------------------------------------------------

def error(one_turn, K, Q):
    """E = M(K(theta)) - K(theta + 2 pi Q). One map call."""
    return one_turn(K)-shift(K, Q)


def map_twist(one_turn, K, Q, J):
    """Twist T of the tori K from the map, by central differences, for tori without neighbours. In each direction d

        V_d = h N_d                                 changes the action J_d by h (omega(L_c, N_d) = 1 if c = d, else 0)
        W_d = (M(K + V_d) - M(K - V_d)) / 2         its image

    with h = STEP (Jx + Jy) for each torus. Two map calls per direction; one direction for a torus with one angle.
    See newton_step.twist."""
    _, [Nx, Ny] = frame(K)
    h = (STEP*np.sum(J, axis=1)).reshape(-1, 1, 1, 1)          # (tori, 1, 1, 1), multiplies N (tori, 4, Nx, Ny)
    Vx = h*Nx
    Wx = (one_turn(K+Vx)-one_turn(K-Vx))/2
    Vy = h*Ny
    if K.shape[-1] == 1:                                        # one angle: N_y = 0, nothing changes in y
        Wy = np.zeros_like(Vy)
    else:
        Wy = (one_turn(K+Vy)-one_turn(K-Vy))/2
    return twist(K, Q, [Vx, Vy], [Wx, Wy])


# ------------------------------ pieces of the loop ------------------------------------------------------------------

def initial_tori(one_turn, J, N, band, start):
    """Starting tori K and tunes Q: start = (K, Q) if given, otherwise circles of actions J on N x N angles and their
    tunes (one map call). Harmonics beyond band are cut."""
    if start is None:
        K = circle(J, N, N)
        Q = circle_tunes(one_turn, K)
    else:
        K, Q = start[0].copy(), start[1].copy()     # copies, since solve changes them in place
    return cut(K, band), Q


def update_error(one_turn, K, Q, E, track):
    """E with the error of the tori where track is True computed again: E = M(K(theta)) - K(theta + 2 pi Q).
    One map call, for those tori only. The other tori keep their E."""
    E = E.copy()
    if track.any():                                 # no map call if there is nothing to track
        E[track] = error(one_turn, K[track], Q[track])
    return E


def newton_update(one_turn, K, Q, E, J, pairs, t, band, resonance, point=None):
    """New tori k and tunes q of the tori t after one Newton step. No map call, unless pairs is None: then the twist
    comes from the map (map_twist).

    point (tori, 4): the tori through these points (set_point), the tunes moved by mean(T) dJ / (2 pi); also returned:
    the tori and tunes of the Newton step alone, for the tori that stop.

    K, Q, E are passed for all tori, since the twist needs the neighbours of t. The tori t go in parts of at most
    POINTS grid points, to stay within the GPU memory."""
    image = E+shift(K, Q)                                       # M(K), from E = M(K) - K(theta + 2 pi Q)
    k = np.empty((len(t),)+K.shape[1:])
    q = np.empty((len(t), 2))
    k_newton, q_newton = (None, None) if point is None else (np.empty_like(k), np.empty_like(q))
    size = max(1, POINTS//(K.shape[-2]*K.shape[-1]))            # tori per part
    for i in range(0, len(t), size):
        part = t[i:i+size]
        if pairs is None:                                       # no neighbours: the twist from the map
            T = map_twist(one_turn, K[part], Q[part], J[part])
        else:
            T = neighbour_twist(K, image, Q, pairs, part)
        dK, dQ = step(K[part], Q[part], E[part], T, band, resonance)
        if point is None:
            k[i:i+size] = set_actions_and_origins(K[part]+dK, J[part])
        else:
            k_newton[i:i+size], q_newton[i:i+size] = K[part]+dK, Q[part]+dQ
            k[i:i+size], dJ = set_point(K[part]+dK, point[part])
            T_mean = np.mean(T, axis=(-2, -1))[..., 0]          # (tori, 2, 2), 2 pi dQ/dJ
            dQ = dQ+np.einsum('tab,tb->ta', T_mean, dJ)/(2*np.pi)
        q[i:i+size] = Q[part]+dQ
    return k, q, k_newton, q_newton


# ------------------------------ the loop ----------------------------------------------------------------------------

def solve(one_turn, J, N, band, pairs, size, limit, resonance=1e-8, steps=60, start=None, E=None, frozen=None,
          point=None):
    """Tori of actions J (tori, 2) on an N x N grid, harmonics up to band. point (tori, 4): the tori through these
    points instead, K(0) = point (J: first guess).

    A torus is converged when a step moves it by less than limit, measured by size (one number per torus); that
    last step is not tracked. A torus with NaN in its error (particles lost), or with an error larger than itself
    (diverged), stops before that step and is not converged.

    pairs: neighbours used for the twist; None: the twist from the map (map_twist), for tori without neighbours.
    start: (K, Q) to start from instead of the circles (and its grid instead of N x N).
    frozen: tori kept as they are, used only as neighbours; E holds their error so they are not tracked again.

    Returns K, Q, E, converged, last step size, steps taken, and the number of map points used."""
    J = np.asarray(J, dtype=float)
    n = len(J)
    tracked = (n if start is None else 0)+(n if E is None else int(np.sum(~frozen)))   # tori tracked before the loop
    K, Q = initial_tori(one_turn, J, N, band, start)
    if E is None:
        E = error(one_turn, K, Q)                   # track every torus
    else:
        E = update_error(one_turn, K, Q, E, ~frozen)    # the frozen tori keep the E passed in
    active = np.ones(n, dtype=bool) if frozen is None else ~frozen    # tori still iterating
    converged = np.zeros(n, dtype=bool)
    last = np.full(n, np.nan)                       # size of the last step
    taken = np.zeros(n, dtype=int)                  # number of steps
    for _ in range(steps):
        t = np.flatnonzero(active)                  # tori to update now
        if not len(t):
            break
        k, q, k_newton, q_newton = newton_update(one_turn, K, Q, E, J, pairs, t, band, resonance, point)
        if pairs is None:                           # the twist from the map: 2 map calls per direction
            tracked += len(t)*(2 if K.shape[-1] == 1 else 4)
        moved = size(k-K[t])                        # how far each torus moved
        stop = moved < limit                        # converged
        if point is not None:                       # a torus that stops keeps the Newton step alone (K(0) within limit)
            k[stop], q[stop] = k_newton[stop], q_newton[stop]
        # Error of the new tori. The converged ones are not tracked: they keep the old image
        # M(K) = E + K(theta + 2 pi Q), so e = M(K) - k(theta + 2 pi q), which is fine because k is within limit
        # of K. The others are tracked.
        e = E[t]+shift(K[t], Q[t])-shift(k, q)
        e = update_error(one_turn, k, q, e, ~stop)
        tracked += int(np.sum(~stop))
        # Lost: NaN in the error (particles lost), or an error larger than the torus itself (Newton diverged; a map
        # without aperture, like Henon, loses no particle). NaN fails the comparison, so it counts as lost.
        largest_error = np.max(np.abs(e).reshape(len(e), -1), axis=1)
        largest_torus = np.max(np.abs(k).reshape(len(k), -1), axis=1)
        lost = ~(largest_error < largest_torus)
        # three cases:
        # lost:            discard the new torus, stop, not converged
        # kept, stop:      keep the new torus, converged
        # kept, not stop:  keep the new torus, step again
        kept = t[~lost]
        K[kept], Q[kept], E[kept] = k[~lost], q[~lost], e[~lost]
        last[kept] = moved[~lost]
        taken[kept] += 1
        converged[t[~lost & stop]] = True
        active[t[lost]] = False                         # stop the lost ones
        active[t[stop]] = False                         # stop the converged ones
    return K, Q, E, converged, last, taken, tracked*K.shape[-2]*K.shape[-1]
