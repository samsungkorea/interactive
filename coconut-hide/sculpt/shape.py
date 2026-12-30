"""Coconut-shell hide, as a signed distance field. Units: cm. z up, floor at z=0, doorway towards +x.
Proportions traced from five photographs; wall thickness and the three seams after published endocarp measurements."""
import os
import numpy as np
from scipy.interpolate import PchipInterpolator
from scipy.ndimage import gaussian_filter, map_coordinates

C = np.array([0, 0, 3.3])                                   # centre the shell is described from
RP = PchipInterpolator(np.radians([0, 12, 25, 42, 62, 90, 108, 125, 180]), [5.38, 5.42, 5.52, 5.74, 5.99, 6.13, 6.33, 6.62, 6.7])
WALL = .40
SEAM = np.radians([62, -58, 181])                           # three seams, between the eyes
EYE = [(np.radians(4), .37, .80, .46), (np.radians(121), .39, .74, .25), (np.radians(-119), .38, .78, .27)]     # azimuth, polar angle, radius, depth; the first is drilled
_rng = np.random.default_rng(11)
_grids = {}

def noise(P, scale, seed=0):
    """smooth 3D noise of unit variance, features about `scale` cm"""
    if seed not in _grids:
        g = gaussian_filter(np.random.default_rng(100 + seed).standard_normal((64, 64, 64)), 1.0, mode='wrap'); _grids[seed] = g / g.std()
    return map_coordinates(_grids[seed], (np.asarray(P) / scale * 2.2).T + 17.3 * (seed + 1), order=1, mode='grid-wrap')

def smin(a, b, k): h = np.clip(.5 + .5 * (b - a) / k, 0, 1); return b * (1 - h) + a * h - k * h * (1 - h)
def smax(a, b, k): return -smin(-a, -b, k)
def sstep(a, b, x): t = np.clip((x - a) / (b - a), 0, 1); return t * t * (3 - 2 * t)
def wrap(a): return (a + np.pi) % (2 * np.pi) - np.pi

def polar(P):
    q = P - C; R = np.linalg.norm(q, axis=1) + 1e-9
    return q, R, np.arccos(np.clip(q[:, 2] / R, -1, 1)), np.arctan2(q[:, 1], q[:, 0])

def eye_pos(i, dr=0.):
    a, t, _, _ = EYE[i]; d = np.array([np.sin(t) * np.cos(a), np.sin(t) * np.sin(a), np.cos(t)]); return C + d * (RP(t) + dr), d

# the shell was sanded by hand: shallow flats all round it
_k = np.arange(46); _u = 1 - 1.55 * (_k + .5) / 46; _a = _k * 2.39996 + _rng.uniform(-.35, .35, 46)
FLAT = np.c_[np.sqrt(1 - _u ** 2) * np.cos(_a), np.sqrt(1 - _u ** 2) * np.sin(_a), _u]; FLATD = _rng.uniform(.035, .10, 46)

def outer(P):
    q, R, th, az = polar(P); top = sstep(1.5, .25, th)
    r = RP(th) * (1 + .012 * np.cos(2 * az + .5) * np.sin(th))
    for s in SEAM:                                          # a low rib along each seam, dying out down the side
        w = np.sin(th) * r * wrap(az - s); r = r + np.sin(np.minimum(th * 3, np.pi / 2)) * (.13 * np.exp(-(w / .95) ** 2) * top + .045 * np.exp(-(w / .30) ** 2) * sstep(1.9, .5, th))
    r = r + .035 * noise(P, 2.6, 1) + .012 * noise(P, 1.0, 2)
    d = R - r
    for n, f in zip(FLAT, FLATD): t = np.arccos(n[2]); d = smax(d, q @ n - (RP(t) - f), .05)
    for i, (a, t, rad, dep) in enumerate(EYE):              # the eyes: thumb-print hollows with a soft lip
        c, n = eye_pos(i); v = P - c; h = v @ n; s = np.linalg.norm(v - h[:, None] * n, axis=1) * (1 + .07 * noise(P, 1.1, 3))
        d = d - .05 * np.exp(-((s - rad * 1.2) / .30) ** 2)
        d = smax(d, -(np.sqrt((s / rad) ** 2 + ((h - .06) / (dep + .06)) ** 2) - 1) * dep, .10)
    return d

def inner(P):
    q, R, th, az = polar(P); thick = sum(.16 * np.exp(-(np.linalg.norm(P - eye_pos(i)[0], axis=1) / .9) ** 4) for i in (1, 2))      # the wall is thicker behind the two blind eyes
    return R - (RP(th) * (1 + .012 * np.cos(2 * az + .5) * np.sin(th)) - WALL - thick + .035 * noise(P, 2.6, 1) + .02 * noise(P, 1.5, 4))

def door(P):
    """an arch sawn through one side, a little lopsided and not quite clean"""
    x, y, z = P.T; hw = np.where(y > 0, 3.22, 3.36); e = 2.25
    k = ((np.abs(y - .05) / hw) ** e + (np.maximum(z, 0) / 5.45) ** e) ** (1 / e)
    return np.maximum((k - 1) * 3.6 + .018 * noise(P, .45, 5) + .02 * noise(P, 1.4, 6), 1.0 - x)

def hole(P):
    c, n = eye_pos(0); v = P - c; h = v @ n; s = np.linalg.norm(v - h[:, None] * n, axis=1)
    return np.maximum(s - .56 - .05 * noise(P, .8, 7) + .02 * noise(P, .3, 8), np.abs(h) - 1.2)

def shell(P):
    d = smax(outer(P), -inner(P), .05); d = smax(d, -door(P), .05); d = smax(d, -hole(P), .05)
    return smax(d, -(P[:, 2] - .02 - .014 * noise(P * [1, 1, 0], 1.6, 9)), .05)

if __name__ == '__main__':
    from skimage.measure import marching_cubes
    from multiprocessing import Pool
    h = float(os.environ.get('VOX', .05)); lo = np.array([-6.9, -6.9, -.25]); n = np.ceil((np.array([6.9, 6.9, 9.4]) - lo) / h).astype(int)
    def slab(k):
        X = np.stack(np.meshgrid(lo[0] + h * np.arange(n[0]), lo[1] + h * np.arange(n[1]), [lo[2] + h * k], indexing='ij'), -1).reshape(-1, 3)
        R = np.linalg.norm(X - C, axis=1); near = (R > 4.3) & (R < 7.6); d = np.full(len(X), .5); d[near] = shell(X[near]); return d.reshape(n[0], n[1]).astype('f4')
    with Pool(4) as p: V = np.stack(p.map(slab, range(n[2])), -1)
    v, f, _, _ = marching_cubes(V, 0, spacing=(h,) * 3); v += lo
    np.savez(os.environ['OUT'] + '/shell.npz', V=v, F=f[:, ::-1]); print(len(v), 'verts', 'z', v[:, 2].min().round(2), v[:, 2].max().round(2), 'width', np.ptp(v[:, :2], axis=0).round(2))
