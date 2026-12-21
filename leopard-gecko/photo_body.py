"""Step 1 of the gecko build: the body's profile as the reference photo shows it.

Fits the axial body (head, trunk, tail) of the gecko in the photo: the spine line through the
photo's camera, the cross-section's height along it (column by column against the photo's outline)
and the tail's centre line traced off the photo and lifted to 3D. rig_gecko.py builds the
anatomical, posable model from this; the photo's pose is then only a pose of that model.
Output: reference/body_fit.npz
"""
import io, json, math, os, struct, sys
import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage
from scipy.interpolate import PchipInterpolator
from scipy.spatial import cKDTree

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import photo_fit as PF

rng = np.random.default_rng(7)
LEN = 24.0


def smooth(a, b, x):
    t = np.clip((x - a) / (b - a), 0, 1)
    return t * t * (3 - 2 * t)


def spow(x, p):
    return np.sign(x) * np.abs(x) ** p


def unit(v):
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-12)


def pchip(keys):
    k = np.array(keys, float)
    return PchipInterpolator(k[:, 0], k[:, 1], extrapolate=True)


# ---------------------------------------------------------------- value noise
_perm = rng.permutation(256)
_perm = np.concatenate([_perm, _perm])
_grad = rng.random(256)


def vnoise(p):
    p = np.asarray(p, float)
    i = np.floor(p).astype(np.int64)
    f = p - i
    u = f * f * (3 - 2 * f)
    i &= 255

    def h(dx, dy, dz):
        return _grad[_perm[_perm[_perm[(i[:, 0] + dx) & 255] + ((i[:, 1] + dy) & 255)] + ((i[:, 2] + dz) & 255)]]

    x00 = h(0, 0, 0) * (1 - u[:, 0]) + h(1, 0, 0) * u[:, 0]
    x10 = h(0, 1, 0) * (1 - u[:, 0]) + h(1, 1, 0) * u[:, 0]
    x01 = h(0, 0, 1) * (1 - u[:, 0]) + h(1, 0, 1) * u[:, 0]
    x11 = h(0, 1, 1) * (1 - u[:, 0]) + h(1, 1, 1) * u[:, 0]
    y0 = x00 * (1 - u[:, 1]) + x10 * u[:, 1]
    y1 = x01 * (1 - u[:, 1]) + x11 * u[:, 1]
    return y0 * (1 - u[:, 2]) + y1 * u[:, 2]


def fbm(p, oct=3):
    s, a, tot = 0.0, 0.5, 0.0
    for o in range(oct):
        s = s + a * vnoise(p * (2 ** o) + o * 17.3)
        tot += a
        a *= 0.5
    return s / tot


# ---------------------------------------------------------------- body loft
class Prof:
    """a profile along the body, sampled every 0.01 cm"""
    grid = np.linspace(0, LEN, 2401)

    def __init__(self, f):
        self.v = f(self.grid).astype(float)

    def __call__(self, s):
        return np.interp(s, self.grid, self.v)


# starting shapes (also the tail beyond what the photo shows); the part the photo shows is fitted below
B0 = pchip([(0, .26), (.3, .31), (.8, .42), (1.5, .55), (2.2, .66), (2.8, .72), (3.4, .72), (4.0, .74),
            (5.0, .86), (7.5, .96), (9.5, .90), (10.8, .80), (11.6, .70), (13.0, .68), (15.0, .58),
            (18.0, .39), (21.0, .23), (24.0, .06)])
# width / height of the cross-section along the body: broad flat head, rounder body, fat tail
RATIO = pchip([(0, 1.05), (.5, 1.3), (1.0, 1.5), (2.8, 1.6), (3.6, 1.35), (4.4, 1.2), (6, 1.3), (10, 1.3), (12.5, 1.2),
               (15, 1.18), (24, 1.1)])
B = Prof(B0)
ZC = Prof(pchip([(0, 1.80), (1.5, 1.76), (3.0, 1.63), (4.0, 1.46), (5.0, 1.33), (7.5, 1.27), (10.0, 1.21),
                 (11.5, 1.00), (13.0, .74), (15.0, .60), (18.0, .41), (21.0, .245), (24.0, .065)]))
A = Prof(lambda s: B0(s) * RATIO(s))
# the tail turns toward the camera side (+Y) once it is past what the photo shows in profile
YAW = pchip([(0, 0), (PF.S_TB - .2, 0), (PF.S_TB + 1.5, -.3), (18, -1.0), (21, -1.75), (24, -2.45)])
EXP = pchip([(0, 2.5), (3.4, 2.5), (5, 2.3), (11, 2.3), (14, 2.1), (24, 2.0)])
KB = .88    # belly half-height relative to the back's

_sf = np.linspace(0, LEN, 4801)
_dx = -np.cos(YAW(_sf)) * (_sf[1] - _sf[0])
_dy = -np.sin(YAW(_sf)) * (_sf[1] - _sf[0])
_cx = np.concatenate([[0], np.cumsum(_dx[:-1])])
_cy = np.concatenate([[0], np.cumsum(_dy[:-1])])


_TAIL = None      # (s where the photo-traced tail starts, its arc-length grid, its points)


def spine(s):
    s = np.asarray(s, float)
    C = np.stack([np.interp(s, _sf, _cx), np.interp(s, _sf, _cy), ZC(s)], -1)
    if _TAIL is not None:
        s0, sg, pts = _TAIL
        Tc = np.stack([np.interp(s, sg, pts[:, k]) for k in range(3)], -1)
        w = smooth(s0, s0 + .8, s)[..., None]
        C = C * (1 - w) + Tc * w
    return C


def frame(s):
    e = 1e-3
    T = unit(spine(np.clip(s + e, 0, LEN)) - spine(np.clip(s - e, 0, LEN)))
    Z = np.array([0, 0, 1.0])
    Lat = unit(np.cross(Z, T))      # -Y for a body heading +X: cos(theta) < 0 is the camera side
    Up = np.cross(T, Lat)
    return T, Lat, Up


def endround(s):
    g0 = np.sqrt(np.clip(1 - (1 - np.clip(s / .26, 0, 1)) ** 2, 0, 1))
    g1 = np.sqrt(np.clip(1 - (1 - np.clip((LEN - s) / .3, 0, 1)) ** 2, 0, 1))
    return g0 * g1


def section(s, v, a=None, b=None):
    th = -np.pi / 2 + 2 * np.pi * v
    n = EXP(s)
    g = endround(s)
    a = (A(s) if a is None else a) * g
    b = (B(s) if b is None else b) * g
    c, sn = np.cos(th), np.sin(th)
    yl = a * spow(c, 2 / n)
    zl = b * np.where(sn < 0, KB, 1.0) * spow(sn, 2 / n)
    return yl, zl, c, sn


def body_raw(s, v):
    yl, zl, c, sn = section(s, v)
    C = spine(s)
    T, Lat, Up = frame(s)
    return C + yl[:, None] * Lat + zl[:, None] * Up, c, sn


# ---- fit the outline to the photo, column by column, on the rasterised silhouette
def body_outline(nu=260, nv=72, scale=4):
    """top/bottom edge rows of the projected loft (no legs, no eyes) per photo column"""
    su = np.linspace(0, min(LEN, PF.S_TB + 1.2), nu + 1)
    U, V = np.meshgrid(su, np.linspace(0, 1, nv + 1), indexing='ij')
    P, _, _ = body_raw(U.ravel(), V.ravel())
    x, y, _ = PF.project(P)
    X, Y = (x * scale).reshape(nu + 1, nv + 1), (y * scale).reshape(nu + 1, nv + 1)
    im = Image.new('L', (PF.PW * scale, PF.PH * scale), 0)
    dr = ImageDraw.Draw(im)
    for i in range(nu):
        for j in range(nv):
            dr.polygon([(X[i, j], Y[i, j]), (X[i + 1, j], Y[i + 1, j]), (X[i + 1, j + 1], Y[i + 1, j + 1]),
                        (X[i, j + 1], Y[i, j + 1])], fill=255)
    m = np.asarray(im) > 127
    cols = m.reshape(PF.PH * scale, PF.PW, scale).any(2)          # per photo column, rows at 1/scale px
    top = np.full(PF.PW, np.nan); bot = np.full(PF.PW, np.nan)
    for c in range(PF.PW):
        r = np.nonzero(cols[:, c])[0]
        if len(r):
            top[c] = r[0] / scale; bot[c] = (r[-1] + 1) / scale
    return top, bot


def fit_outline(iters=14):
    xs, gt, gb = PF.outline()
    best = (1e9, None)
    st = (xs - PF.XS) * PF.K
    xi = xs.astype(int)
    for it in range(iters):
        top, bot = body_outline()
        mt, mb = top[xi], bot[xi]
        bad = np.isnan(mt)
        mt[bad], mb[bad] = gt[bad], gb[bad]
        err = (np.abs(mt - gt).mean() + np.abs(mb - gb).mean()) / 2
        if err < best[0]:
            best = (err, (B.v.copy(), ZC.v.copy(), A.v.copy()))
        print(f'  outline fit {it}: mean edge error {err:.2f} px, worst {max(np.abs(mt - gt).max(), np.abs(mb - gb).max()):.1f} px')
        h_t = np.maximum(gb - gt, 2.0)
        h_m = np.maximum(mb - mt, .5)
        tip = smooth(.1, .26, st)           # only the very tip is a cap
        scale = np.exp(ndimage.gaussian_filter1d(np.log(h_t / h_m), 3.0, mode='nearest') * .8 * tip)
        dmid = ndimage.gaussian_filter1d(((mt + mb) - (gt + gb)) / 2 * PF.K / PF.CE, 3.0, mode='nearest') * .8 * tip
        bs = np.interp(Prof.grid, st, B(st) * scale)
        zs = np.interp(Prof.grid, st, ZC(st) + dmid)
        w = smooth(PF.S_TB + .05, PF.S_TB - .25, Prof.grid)
        bt = B0(Prof.grid) * (bs[np.searchsorted(Prof.grid, PF.S_TB)] / B0(PF.S_TB))
        bs = ndimage.gaussian_filter1d(bs, 14, mode='nearest')
        zs = ndimage.gaussian_filter1d(zs, 14, mode='nearest')
        B.v = w * bs + (1 - w) * bt
        zrest = KB * B.v * endround(Prof.grid) + .015
        ztb = zs[np.searchsorted(Prof.grid, PF.S_TB)]
        t2 = smooth(PF.S_TB, PF.S_TB + 2.6, Prof.grid)
        ZC.v = w * zs + (1 - w) * (ztb * (1 - t2) + zrest * t2)
        A.v = B.v * RATIO(Prof.grid)
        cap_snout()
    B.v, ZC.v, A.v = best[1]
    B.v = ndimage.gaussian_filter1d(B.v, 20, mode='nearest')
    ZC.v = ndimage.gaussian_filter1d(ZC.v, 20, mode='nearest')
    cap_snout()


def cap_snout():
    """the snout tip is a round cap sized by the section just behind it"""
    g = Prof.grid
    for P_ in (B, ZC):
        P_.v = np.where(g < .26, np.interp(.26, g, P_.v), P_.v)
    A.v = B.v * RATIO(Prof.grid)


print('fitting outline to the photo…')
fit_outline()


def trace_tail():
    """the tail's centre line in the photo (skeleton of the mask past the hips), lifted to 3D:
    each photo point keeps its pixel, and the depth toward the camera grows along the tail until
    the tail is as long as the model's"""
    global _TAIL
    from skimage.morphology import skeletonize
    from scipy.interpolate import splprep, splev
    import collections
    t = PF.MASK.copy(); t[:, :194] = False
    lab, _ = ndimage.label(t)
    t = lab == np.argmax(np.bincount(lab.ravel())[1:]) + 1
    S = 4
    tu = np.kron(t, np.ones((S, S), bool))
    tu = ndimage.binary_opening(ndimage.gaussian_filter(tu.astype(float), 2) > .5, iterations=2)
    sk = skeletonize(tu)
    pts = set(zip(*np.nonzero(sk)))
    start = min(pts, key=lambda p: (p[1] - 196 * S) ** 2 + (p[0] - 72 * S) ** 2)
    prev = {start: None}; q = collections.deque([start])
    while q:
        p = q.popleft()
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                nb = (p[0] + dy, p[1] + dx)
                if nb in pts and nb not in prev:
                    prev[nb] = p; q.append(nb)
    end = max(prev, key=lambda p: p[0])
    path = []; p = end
    while p:
        path.append(p); p = prev[p]
    path = np.array(path[::-1], float)
    cx, cy = (path[:, 1] + .5) / S, (path[:, 0] + .5) / S
    s_a = PF.S_TB - 1.0
    ss = np.linspace(s_a, PF.S_TB - .2, 12)
    bx, by, _ = PF.project(spine(ss))
    k = cx > bx[-1] + 5
    # the skeleton stops one radius short of the tip: carry it on along its last direction
    d = np.array([cx[-1] - cx[-12], cy[-1] - cy[-12]]); d /= np.linalg.norm(d)
    ex, ey = cx[-1] + d[0] * 2.5, cy[-1] + d[1] * 2.5
    xs = np.concatenate([bx, cx[k], [ex]]); ys = np.concatenate([by, cy[k], [ey]])
    w = np.ones(len(xs)); w[:len(bx)] = 6; w[-1] = 6
    tck, _ = splprep([xs, ys], w=w, s=len(xs) * .35)
    x, y = splev(np.linspace(0, 1, 2000), tck)
    li = np.concatenate([[0], np.cumsum(np.hypot(np.diff(x), np.diff(y)))])
    tt = li / li[-1]
    Y0 = spine(s_a)[1]

    def lift(Ym):
        Y = Y0 + Ym * smooth(.12, .78, tt)
        return np.stack([-(x - PF.XS) * PF.K, Y, ((PF.YG - y) * PF.K + Y * PF.SE) / PF.CE], -1)

    def length(P):
        return np.linalg.norm(np.diff(P, axis=0), axis=1).sum()

    target = LEN - s_a
    lo, hi = 0.0, 30.0
    for _ in range(60):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if length(lift(mid)) < target else (lo, mid)
    P = lift(lo)
    sg = s_a + np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))])
    _TAIL = (s_a, sg, P)
    print(f'  tail traced from the photo: {li[-1]:.0f} px long, curls {lo:.1f} cm toward the camera')


trace_tail()

# ---- dump: everything along the body's parameter u (cm along X; the traced tail beyond)
u = np.linspace(0, LEN, 4801)
np.savez(os.path.join(HERE, 'reference', 'body_fit.npz'), u=u, C=spine(u), B=B(u), A=A(u), EXP=EXP(u), KB=KB,
         LEN=LEN)
print('wrote reference/body_fit.npz')
