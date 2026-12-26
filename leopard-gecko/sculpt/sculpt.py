"""Leopard gecko sculpted from scratch as a signed distance field. Every number here was read off
the reference photos (top view on the hand, head close-up, the standing side views); nothing comes
from the earlier parametric model. cm, snout at x=0 looking along +x, +y the animal's left, z up,
ground z=0. Snout-vent 12 cm."""
import os, sys, time
import numpy as np
from scipy.interpolate import CubicSpline, PchipInterpolator
from scipy.spatial import cKDTree

VOX = float(os.environ.get('VOX', .04))
OUT = os.environ.get('OUT', '/tmp/gecko')


def smin(a, b, k):
    h = np.clip(k - np.abs(a - b), 0, None) / k
    return np.minimum(a, b) - h * h * k / 4


def smax(a, b, k):
    return -smin(-a, -b, k)


def sstep(a, b, x):
    t = np.clip((x - a) / (b - a), 0, 1)
    return t * t * (3 - 2 * t)


unit = lambda v: np.asarray(v, float) / np.linalg.norm(v)

# ------------------------------------------------ the axis: snout to tail tip, through the widest level
AX = np.array([  # s, y, z
    (0, .42, 2.17), (1, .30, 2.32), (2, .19, 2.50), (3, .09, 2.56), (4, .02, 2.41), (5, 0, 2.15), (6.5, .02, 1.98),
    (8, .06, 1.93), (9.5, .04, 1.88), (11, -.02, 1.74), (12, -.05, 1.48), (13, -.05, 1.24), (14.2, .02, 1.07),
    (15.4, .18, 1.00), (16.6, .42, .84), (17.8, .78, .61), (19.1, 1.36, .325), (20.4, 2.10, .15)])
L = AX[-1, 0]
_ys, _zs = CubicSpline(AX[:, 0], AX[:, 1]), PchipInterpolator(AX[:, 0], AX[:, 2])
#        s    half-width  up    down   n(top) n(bottom)
SEC = np.array([
    # head: outline from the close-up on the rock, a long straight wedge with a thin flat jaw; widths from above
    (.36, .42, .42, .37, 2.1, 2.2), (.50, .50, .50, .425, 2.1, 2.2), (.70, .61, .61, .475, 2.2, 2.2), (1.0, .72, .77, .53, 2.5, 2.3),
    (1.5, .86, .97, .56, 2.8, 2.6), (2.0, 1.10, 1.10, .66, 3.1, 2.9), (2.5, 1.34, 1.19, .74, 3.2, 3.0),
    (3.0, 1.46, 1.21, .78, 3.1, 3.0), (3.5, 1.27, 1.14, 0.8, 2.7, 2.7), (4.1, 0.98, 1.04, 0.83, 2.3, 2.2),
    (4.7, 0.89, 0.99, 0.89, 2.1, 2.1), (5.4, 1.0, 1.09, 1.0, 2.2, 2.2), (6.5, 1.25, 1.32, 1.14, 2.2, 2.3),
    (7.6, 1.46, 1.41, 1.22, 2.2, 2.4), (8.6, 1.52, 1.40, 1.24, 2.2, 2.4), (9.6, 1.37, 1.28, 1.15, 2.2, 2.4), (10.4, 1.14, 1.10, .98, 2.2, 2.3),
    (11.1, .95, .90, .83, 2.2, 2.2), (12.0, .73, .70, .68, 2.1, 2.1), (12.6, .87, .80, .78, 2.1, 2.1),
    # tail, measured on the hand photo: stays fat for 40 % of its length, blunt at the tip
    (13.4, 1.058, 0.966, 0.920, 2.1, 2.2), (14.3, 1.115, 1.012, 0.977, 2.1, 2.2), (15.6, 1.092, 0.966, 0.931, 2.1, 2.2), (16.6, 0.966, 0.839, 0.793, 2.1, 2.2),
    (17.4, 0.805, 0.690, 0.644, 2.1, 2.1), (18.1, 0.621, 0.540, 0.494, 2.1, 2.1), (18.7, 0.460, 0.414, 0.368, 2.0, 2.0), (19.4, 0.299, 0.276, 0.241, 2.0, 2.0),
    (20.0, 0.201, 0.190, 0.167, 2.0, 2.0), (20.28, 0.155, 0.144, 0.132, 2.0, 2.0)])
S0, S1 = SEC[0, 0], SEC[-1, 0]
sec = PchipInterpolator(SEC[:, 0], SEC[:, 1:])
_t = np.linspace(S0, S1, 1600)
CL = np.c_[-_t, _ys(_t), _zs(_t)]
TAN = np.gradient(CL, axis=0); TAN /= np.linalg.norm(TAN, axis=1, keepdims=True)     # towards the tail
LAT = np.cross(np.array([0, 0, 1.0]), -TAN); LAT /= np.linalg.norm(LAT, axis=1, keepdims=True)  # left
UP = np.cross(-TAN, LAT)
CT = cKDTree(CL)


def frame(s):
    i = int(np.argmin(np.abs(_t - s)))
    return CL[i], -TAN[i], LAT[i], UP[i]                # origin, forward, left, up


def place(s, fwd, left, up):
    o, f, l, u = frame(s)
    return o + fwd * f + left * l + up * u


def axis_coords(P):
    _, i = CT.query(P, workers=-1)
    d = P - CL[i]
    ax = np.einsum('ij,ij->i', d, TAN[i])
    return _t[i] + np.where((i > 0) & (i < len(_t) - 1), ax, 0), ax, np.einsum('ij,ij->i', d, LAT[i]), np.einsum('ij,ij->i', d, UP[i]), i


_rs = np.linspace(12.1, 20.4, 600)
_rp = np.r_[0, np.cumsum(np.diff(_rs) / np.interp(_rs[1:], [12.1, 15.5, 20.4], [.40, .38, .22]))]


def rings(s):
    """the tail's segments: running number, whole part = which ring, fraction = front to back"""
    return np.interp(s, _rs, _rp)


def mouth_z(s):
    return np.interp(s, [0, .25, .52, .91, 1.31, 1.68, 1.92, 2.10, 2.27, 2.42, 3], [2.10, 2.11, 2.165, 2.235, 2.345, 2.47, 2.55, 2.57, 2.545, 2.495, 2.47])


# seen from below the jaw is a blunt, evenly rounded U: its edge bows outwards all the way, never in beside the eyes
JAW = PchipInterpolator([.36, .50, .70, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5], [.56, .64, .745, .885, 1.045, 1.20, 1.35, 1.46, 1.27])


def trunk(P):
    s, ax, y, z, i = axis_coords(P)
    sc = np.clip(s, S0, S1)
    a, zt, zb, nt, nb = sec(sc).T
    a = a + np.where(sc < 3.5, JAW(np.minimum(sc, 3.5)) - a, 0) * np.clip((.80 - (z + _zs(sc) - mouth_z(sc))) / .80, 0, 1)            # the side of the face falls straight to the mouth, no ledge
    a = a - .5 * np.where(i == 0, np.clip(-ax, 0, .4), 0)                                                 # the tip closes without a corner
    a = a * (1 - .05 * sstep(.03, -.07, z + _zs(sc) - mouth_z(sc)) * sstep(2.5, 1.7, s))       # the lower jaw sits inside the upper lip
    a = a * (1 - .22 * sstep(-.05, .85, z / zt) * sstep(1.45, .95, s) * sstep(.1, .45, s))                 # muzzle: narrow flat top, wide lips
    w = sstep(-.25, .25, z / np.maximum(a, .05))
    b = zb + (zt - zb) * w; n = nb + (nt - nb) * w
    k = ((np.abs(y) / a) ** n + (np.abs(z) / b) ** n) ** (1 / n)
    r = np.sqrt(y * y + z * z)
    cap = np.where(i == 0, np.maximum(-ax, 0) / (.31 - .035 * sstep(-.06, -.13, z)), np.where(i == len(_t) - 1, np.maximum(ax, 0) / .12, 0))
    pw = 2 + .2 * sstep(.05, -.15, z); k = np.where(cap > 0, (k ** pw + cap ** pw) ** (1 / pw), k); r = np.sqrt(r * r + np.where(cap > 0, ax * ax, 0))
    d = np.where(k > 1e-3, r * (1 - 1 / np.maximum(k, 1e-3)), -b)
    d = np.maximum(d, -np.minimum(a, b))
    # mouth: from the snout tip back to below the hind edge of the eye, a shallow smile
    h = z + (_zs(sc) - mouth_z(sc))
    m = sstep(2.46, 2.25, s)
    d = d + m * (.042 + .008 * sstep(.3, .8, s)) / .05 * (.05 * np.exp(-(h / .035) ** 2) - .006 * np.exp(-((h - .10) / .07) ** 2) - .006 * np.exp(-((h + .10) / .07) ** 2))
    # the angle of the jaw: the mouth line runs on as a fold, the cheek hangs over it, two short folds behind
    sd_ = sstep(.5, .8, np.abs(y) / a); g = z + _zs(sc) - np.interp(s, [2.2, 2.5, 2.9, 3.3], [2.56, 2.45, 2.27, 2.16])
    jw = sd_ * sstep(2.25, 2.5, s) * sstep(3.35, 3.0, s)
    d = d + jw * (.038 * np.exp(-(g / .045) ** 2) - .018 * np.exp(-((g + .17) / .12) ** 2) - .018 * np.exp(-((g - .13) / .09) ** 2))
    d = d + .022 * sd_ * sstep(-.1, -.3, g) * (np.exp(-((s - 2.72 + .3 * g) / .04) ** 2) + np.exp(-((s - 3.02 + .3 * g) / .04) ** 2))
    # the crown dips between the eyes
    d = d + .085 * np.exp(-((s - 1.45) / .50) ** 2 - (y / .24) ** 2) * (z > 0)
    d = d + .022 * np.exp(-((s - .92) / .24) ** 2 - ((z - .26) / .20) ** 2) * sstep(.25, .45, np.abs(y))     # hollow before the eye
    # soft skin folds: gular fold and neck, flank wrinkles low on the side
    lo = sstep(.25, -.35, z)
    d = d + .035 * lo * np.exp(-((s - 3.75 - .25 * z) / .07) ** 2) + .02 * lo * np.exp(-((s - 4.35 - .2 * z) / .07) ** 2)
    # wrinkles: upright creases down the flanks, slack folds round the neck, faint cross-lines everywhere on the back
    q = s + .10 * np.sin(z * 4.1 + s * 1.3) + .07 * np.sin(z * 9 - s * 2.1 + y)
    lowf = np.exp(-((z / zb + .38) / .42) ** 2)
    fl = sstep(5.6, 6.6, s) * sstep(11.0, 9.8, s) * lowf
    nk = sstep(3.3, 3.9, s) * sstep(5.7, 5.0, s) * sstep(.55, -.1, z / zb)
    cr = lambda x: np.abs(np.sin(x)) ** .7 - .72                                # rounded folds, narrow creases
    d = d - .034 * fl * cr(np.pi * q / .27) * (.75 + .25 * np.sin(s * 5.3 + z * 3)) - .030 * nk * cr(np.pi * (q - .35 * z) / .31)
    d = d - .007 * sstep(4.5, 6, s) * sstep(12.3, 11, s) * sstep(-.3, .2, z) * np.sin(2 * np.pi * (q + .05 * np.sin(y * 7)) / .19)
    # the tail's rings: fat segments with narrow grooves
    tl = sstep(12.2, 13.2, s) * sstep(20.1, 18.6, s)
    fr = rings(s) % 1                                     # each ring swells backwards and laps over the next
    saw = fr ** 1.3 * sstep(1.0, .86, fr)
    d = d - tl * .075 * np.sqrt(np.clip(a, 0, 1)) * (saw - .45)
    # back: a faint groove along the spine between the long muscles
    bk = sstep(4.6, 6.0, s) * sstep(12, 10.5, s) * (z > 0)
    d = d + bk * .03 * np.exp(-(y / .16) ** 2)
    return d


def ell(P, c, M, r):
    q = (P - c) @ np.asarray(M).T / np.asarray(r)
    k0 = np.linalg.norm(q, axis=1); k1 = np.linalg.norm(q / np.asarray(r), axis=1)
    return k0 * (k0 - 1) / np.maximum(k1, 1e-9)


def cone(P, a, b, ra, rb):
    a, b = np.asarray(a, float), np.asarray(b, float)
    ba = b - a; t = np.clip((P - a) @ ba / (ba @ ba), 0, 1)
    return np.linalg.norm(P - a - t[:, None] * ba, axis=1) - (ra + (rb - ra) * t)


# ------------------------------------------------ eyes
EYES = []
for sd in (1, -1):
    o, f, l, u = frame(1.50)
    c = place(1.50, 0, sd * .48, .53)
    out = unit(.36 * f + sd * l + .14 * u)
    f = unit(f * [1, 1, 0]); u = np.array([0, 0, 1.0])
    fw = unit(f - out * (f @ out)); upv = np.cross(out, fw) * 1.0
    upv *= np.sign(upv @ u)
    EYES.append(dict(c=c, out=out, f=fw, u=upv, side=sd))
R_EYE = .46
# the opening, traced: low point in front, the upper edge climbing backwards to a square corner, a steep hind edge
OPEN = np.array([(.385, -.10), (.385, .11), (.315, .235), (.12, .305), (-.14, .305), (-.375, .25), (-.385, .06), (-.28, -.10), (-.13, -.21),
                 (.03, -.258), (.24, -.212)]) * .95
_th = np.arctan2(OPEN[:, 1], OPEN[:, 0]); _o = np.argsort(_th); _th = _th[_o]
_x = np.r_[OPEN[_o], OPEN[_o][:1]]
_pp = np.concatenate([a + (b - a) * np.linspace(0, 1, 40, endpoint=False)[:, None] for a, b in zip(_x, _x[1:])])
_pa, _pr = np.arctan2(_pp[:, 1], _pp[:, 0]), np.hypot(*_pp.T); _o = np.argsort(_pa); _pa, _pr = _pa[_o], _pr[_o]
_w = np.exp(-(np.arange(-14, 15) / 6.) ** 2); _w /= _w.sum()                     # rounds the traced points, not the two corners
_sm = np.convolve(np.r_[_pr[-14:], _pr, _pr[:14]], _w, 'valid')
CF, CR = np.arctan2(-.10, .385), np.arctan2(.25, -.375)
_k = np.exp(-(np.angle(np.exp(1j * (_pa - CF))) / .16) ** 2) + np.exp(-(np.angle(np.exp(1j * (_pa - CR))) / .16) ** 2); _k = np.clip(_k, 0, 1)
_pr = _sm + (_pr - _sm) * _k



def eye_opening(q):
    """distance outside the edge of the lids (negative in the opening), the angle, and how near a corner"""
    a = np.arctan2(q[:, 1], q[:, 0]); r = np.hypot(q[:, 0], q[:, 1])
    c = np.exp(-(np.angle(np.exp(1j * (a - CF))) / .13) ** 2) + np.exp(-(np.angle(np.exp(1j * (a - CR))) / .13) ** 2)
    return (r - np.interp(a, _pa, _pr, period=2 * np.pi)) * .9, a, c


# ------------------------------------------------ limbs
def limb(kind, sd, J, toes):
    return dict(kind=kind, side=sd, J=[np.array(j, float) * [1, sd, 1] for j in J], fan=toes)


LIMBS = [  # shoulder/hip, elbow/knee, wrist/ankle, palm centre;  heading of the middle toe (deg from +x, outward)
    limb('arm', 1, [(-5.25, .62, 1.80), (-5.85, 1.85, 1.62), (-5.05, 2.40, .42), (-4.78, 2.52, .17)], 35),
    limb('arm', -1, [(-5.15, .62, 1.80), (-4.95, 2.04, 1.60), (-4.05, 2.42, .42), (-3.80, 2.54, .17)], 30),
    limb('leg', 1, [(-11.05, .50, 1.58), (-9.95, 1.90, 1.62), (-10.75, 2.60, .46), (-10.40, 2.80, .17)], 40),
    limb('leg', -1, [(-11.15, .50, 1.58), (-10.75, 2.05, 1.58), (-11.95, 2.50, .46), (-11.68, 2.74, .17)], 48)]
R = {'arm': dict(root=.50, mid=.43, joint=.33, low=.345, wrist=.225, palm=.28),
     'leg': dict(root=.62, mid=.56, joint=.39, low=.41, wrist=.235, palm=.29)}
TOES = {'arm': ([-78, -38, 0, 36, 74], [.55, .72, .80, .74, .58]),
        'leg': ([-62, -28, 0, 28, 82], [.58, .80, .98, 1.00, .70])}      # first digit is the inner one


def toe_paths(m):
    P = m['J'][3]; sd = m['side']; out = []
    ang, ln = TOES[m['kind']]
    rp = R[m['kind']]['palm']
    for a, le in zip(ang, ln):
        th = np.radians((m['fan'] + a)) * sd
        d = np.array([np.cos(th), np.sin(th), 0]); side = np.array([-d[1], d[0], 0]) * np.sign(a + .01) * sd
        b = P + d * rp * .72 + [0, 0, 0]
        p = [b, b + d * le * .36 + [0, 0, .035], b + d * le * .70 + side * -.02 + [0, 0, -.02], b + d * le + side * -.05]
        for q, z in zip(p, (.15, .205, .150, .085)):
            q[2] = z
        out.append(np.array(p))
    return out


def limb_d(P, m):
    S, E, W, H = m['J']; r = R[m['kind']]; sd = m['side']
    leg = m['kind'] == 'leg'
    mu = S + (E - S) * .5; ml = E + (W - E) * .32
    d = cone(P, S, mu, r['root'], r['mid'])
    d = smin(d, cone(P, mu, E, r['mid'], r['joint']), .15)
    # elbow/knee: skin over bone, slightly pointed
    d = smin(d, cone(P, E, ml, r['joint'], r['low']), .12)
    d = smin(d, cone(P, ml, W, r['low'], r['wrist']), .15)
    d = smin(d, cone(P, W, H + [0, 0, .06], r['wrist'], r['wrist'] * .8), .12)
    d = smin(d, ell(P, H, np.eye(3), (r['palm'], r['palm'], .135)), .14)
    if leg:   # thigh muscle behind, calf
        d = smin(d, ell(P, S + (E - S) * .42 + [-.16, 0, -.06], frame_to(E - S), (.85, .42, .46)), .25)
        d = smin(d, ell(P, E + (W - E) * .35 + [-.07, 0, .02], frame_to(W - E), (.55, .27, .30)), .15)
    else:
        d = smin(d, ell(P, E + (W - E) * .30 + [-.03, 0, 0], frame_to(W - E), (.5, .25, .27)), .12)
    for p in toe_paths(m):
        t = cone(P, p[0], p[1], .11, .092)
        t = smin(t, cone(P, p[1], p[2], .092, .078), .03)
        t = smin(t, cone(P, p[2], p[3], .078, .076), .03)
        dr = unit(p[3] - p[2])
        for q, r_ in ((p[1], .108), (p[2], .094)):                                        # knuckles
            t = smin(t, np.linalg.norm(P - q - [0, 0, .008], axis=1) - r_, .025)
        dr = unit(dr * [1, 1, 0]); k_ = p[3] + dr * .10 + [0, 0, .012]
        t = smin(t, smin(cone(P, p[3] + [0, 0, .015], k_, .046, .034), cone(P, k_, k_ + dr * .10 + [0, 0, -.065], .034, .012), .02), .02)      # claw, hooked down
        d = smin(d, t, .07)
    return d


def frame_to(v):
    x = unit(v); y = unit(np.cross([0, 0, 1.0], x)); return np.array([x, y, np.cross(x, y)])


# ------------------------------------------------ evaluation on a grid, every part only in its own box
class Grid:
    def __init__(s, lo, hi, h):
        s.h = h; s.lo = np.array(lo); s.n = np.ceil((np.array(hi) - lo) / h).astype(int) + 1
        s.v = np.full(s.n, 1.0, np.float32)

    def op(s, lo, hi, fn):
        a = np.clip(((np.array(lo) - s.lo) / s.h).astype(int), 0, s.n - 1); b = np.clip(((np.array(hi) - s.lo) / s.h).astype(int) + 1, 1, s.n)
        for x0 in range(a[0], b[0], 40):
            x1 = min(x0 + 40, b[0])
            g = np.stack(np.meshgrid(*[s.lo[k] + s.h * np.arange(*r) for k, r in enumerate(((x0, x1), (a[1], b[1]), (a[2], b[2])))], indexing='ij'), -1)
            cur = s.v[x0:x1, a[1]:b[1], a[2]:b[2]]
            P = g.reshape(-1, 3)
            cur[...] = fn(P, cur.ravel().astype(float)).reshape(cur.shape)


def build(h=VOX):
    from skimage.measure import marching_cubes
    G = Grid((-21, -4.3, -.1), (.4, 4.3, 4.3), h)
    y = CL[:, 1]
    near = lambda f: (lambda P, c: _near(P, c, f))

    def _near(P, c, f):
        m = CT.query(P, distance_upper_bound=2.0, workers=-1)[0] < 2.0
        c[m] = f(P[m]); return c
    G.op((-21, -2.2, -.1), (.4, 3.2, 4.3), near(trunk))
    for e in EYES:       # bulging lid, its opening, a raised rim
        R3 = np.array([e['f'], e['u'], e['out']])

        def f(P, c, e=e, R3=R3):
            q = (P - e['c']) @ R3.T
            q3 = np.linalg.norm(q, axis=1)
            # a globe of its own: a furrow parts it from crown and muzzle, deepest before and behind
            ring = np.exp(-((q3 - .66) / .14) ** 2) * sstep(-.15, .20, q[:, 1])
            c = c + (.012 + .042 * (np.abs(q[:, 0]) / np.maximum(q3, .1)) ** 2) * ring
            d = smin(c, ell(P, e['c'], R3, (.53, .485, .495)), .13)
            el, an, co = eye_opening(q); upper = (an > CF) & (an < CR)
            op = np.maximum(el, .06 - q[:, 2])
            d = smax(d, -op, .03)
            # the lids themselves are separate, moving folds (export.py); here only the soft crease they grow out of
            return d + .010 * np.exp(-((el - .125) / .035) ** 2) * (q[:, 2] > 0)
        G.op(e['c'] - .9, e['c'] + .9, f)
    for sd in (1, -1):   # nostril, ear
        n = place(.42, .16, sd * .30, .22); ear = place(2.82, 0, sd * 1.47, .20)
        o, fr, lt, up = frame(2.8)
        Me = np.array([unit(fr + .35 * up), lt, unit(up - .35 * fr)])
        G.op(n - .3, n + .3, lambda P, c: smax(c, -ell(P, n + [.0, sd * .06, .01], np.eye(3), (.062, .14, .072)), .03))
        G.op(ear - .6, ear + .6, lambda P, c: smax(c, -ell(P, ear, Me, (.14, .21, .29)), .09))
    for m in LIMBS:
        pts = np.vstack(m['J'] + toe_paths(m))
        G.op(pts.min(0) - .9, pts.max(0) + .9, lambda P, c, m=m: smin(c, limb_d(P, m), .28))
    V, F, _, _ = marching_cubes(G.v, 0.0, spacing=(h,) * 3)
    V = V + G.lo
    q = V[F]; vol = np.einsum('ij,ij->i', q[:, 0], np.cross(q[:, 1], q[:, 2])).sum()
    return V.astype(float), (F if vol > 0 else F[:, ::-1])          # faces look outwards


def biggest(V, F):
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    n, l = connected_components(coo_matrix((np.ones(len(F) * 2), (F[:, [0, 1]].ravel(), F[:, [1, 2]].ravel())), shape=(len(V),) * 2), directed=False)
    k = np.bincount(l).argmax(); keep = l == k
    ix = np.cumsum(keep) - 1
    return V[keep], ix[F[keep[F[:, 0]]]], n


def normals(V, F):
    fn = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]]); N = np.zeros_like(V)
    for k in range(3):
        np.add.at(N, F[:, k], fn)
    return N / np.maximum(np.linalg.norm(N, axis=1, keepdims=True), 1e-12)


def limb_dist(V):
    d = np.full(len(V), 9.0); t = np.full(len(V), 9.0)
    for m in LIMBS:
        S, E, W, H = m['J']
        d = np.minimum(d, np.minimum(cone(V, S + (E - S) * .35, E, .5, .42), cone(V, E, W, .42, .28)))
        t = np.minimum(t, np.linalg.norm((V - H) * [1, 1, 1], axis=1))
    return d, t


def tubercles(V, F, N):
    """the raised knobs: rows of domes over back, flanks, tail and limbs, small on the head, none on
    the belly, snout, hands and feet"""
    rng = np.random.default_rng(4)
    s, ax, y, z, _ = axis_coords(V)
    a, zt, zb, _, _ = sec(np.clip(s, S0, S1)).T
    dl, dh = limb_dist(V)
    onlimb = sstep(.10, .02, dl) * (np.abs(y) > a * .8)
    dors = sstep(-.45, .05, z / zb)
    head = sstep(3.6, 2.4, s)
    size = dors * sstep(.9, 2.2, s) * sstep(20, 18, s) * (1 - .58 * head) * sstep(1.35, 2.3, s)
    size = np.maximum(size * (1 - onlimb), onlimb * .42 * sstep(-.35, .3, N[:, 2])) * sstep(.55, .95, dh)
    tl = s > 12.5                                          # on the tail one row to a ring, near its hind edge, front half only
    size = np.where(tl, size * .62 * sstep(17.4, 16.0, s) * (np.abs(rings(s) % 1 - .66) < .10), size)
    for e in EYES:
        size *= sstep(.62, .78, np.linalg.norm(V - e['c'], axis=1))
    for g in (1, -1): size = size * sstep(.36, .46, np.linalg.norm(V - place(2.82, 0, g * 1.44, .20), axis=1))
    A = np.nonzero(size > .12)[0]; A = rng.permutation(A)
    pitch = np.where(onlimb > .5, .30, np.where(s < 3.4, .205, np.where(tl, .27, .345 - .07 * sstep(.35, -.35, z / zb))))
    left = np.ones(len(V), bool); seeds = []
    T = cKDTree(V)
    for i in A:                                        # poisson-disc on the surface
        if left[i]:
            seeds.append(i); left[T.query_ball_point(V[i], pitch[i] * .92 * rng.uniform(.86, 1.12))] = False
    seeds = np.array(seeds); st = cKDTree(V[seeds])
    d, j = st.query(V)
    rad = (.050 + .042 * size[seeds]) * rng.uniform(.80, 1.18, len(seeds))
    hgt = .074 * size[seeds] * rng.uniform(.75, 1.15, len(seeds))
    u = np.clip(d / rad[j], 0, 1)
    return hgt[j] * (1 - u * u) ** 1.35, len(seeds)


def paint(V, N, hgt):
    lin = lambda *c: (np.array(c) / 255.) ** 2.2
    s, ax, y, z, _ = axis_coords(V)
    a, zt, zb, _, _ = sec(np.clip(s, S0, S1)).T
    dl, dh = limb_dist(V)
    li = (sstep(.34, .05, dl) * sstep(.70, 1.15, np.abs(y) / a) * sstep(-.03, .22, trunk(V)))[:, None]      # not the flank behind the elbow
    mix = lambda p, q, t: p * (1 - t) + q * t
    yel, org, whi, ink, pin = lin(214, 166, 66), lin(208, 144, 66), lin(226, 214, 200), lin(34, 25, 21), lin(226, 188, 172)
    up = sstep(-.55, -.05, z / zb); hd = sstep(3.9, 3.2, s)
    up = (up * (1 - hd) + hd * sstep(.10, .42, V[:, 2] - mouth_z(s)))[:, None]      # white lips and cheeks
    tail = sstep(12.95, 13.2, s)[:, None]
    base = mix(yel, lin(236, 206, 104), sstep(3.6, 2.0, s)[:, None])            # paler head
    base = mix(base, org, sstep(10.6, 12.2, s)[:, None])
    base = mix(base, whi, tail)
    base = mix(whi, base, np.maximum(up, tail))
    base = mix(base, org, li)
    base = mix(base, base * .45 + .55 * lin(246, 222, 142), .75 * sstep(.004, .035, hgt)[:, None])       # knobs catch paler pigment
    rng = np.random.default_rng(9)
    eld = np.full(len(V), 9.0)                            # distance from the lids: a spot is either whole or not there
    for e in EYES:
        q = (V - e['c']) @ np.array([e['f'], e['u'], e['out']]).T; el = eye_opening(q)[0]
        eld = np.minimum(eld, np.where((q[:, 2] > 0) & (np.linalg.norm(q, axis=1) < .9), el, 9))
    ok = np.nonzero((up[:, 0] > .75) & (s < 13.4) & (eld > .19))[0]
    T = cKDTree(V); left = np.ones(len(V), bool); sd, rd = [], []
    for i in rng.permutation(ok)[:60000]:
        if left[i]:
            body = s[i] >= 3.2 and li[i, 0] <= .5
            r = rng.choice([.075, .11, .15, .19], p=[.2, .3, .3, .2]) * rng.uniform(.9, 1.1) if body else (rng.choice([.07, .10, .13]) if s[i] < 3.2 else .07) * rng.uniform(.85, 1.15)
            if eld[i] < 1: r = min(r, (eld[i] - .10) / 1.25)
            sd.append(i); rd.append(r)
            if body and r > .1 and rng.random() < .55:       # many are two or three run together
                for _ in range(rng.integers(1, 3)):
                    o = rng.normal(size=3); o *= r * 1.25 / np.linalg.norm(o); sd.append(T.query(V[i] + o)[1]); rd.append(r * rng.uniform(.55, .9))
            r = max(r, .125) if body else r; left[T.query_ball_point(V[i], r * (3.1 if s[i] < 3.2 else 4.2))] = False
    st = cKDTree(V[sd]); d, j = st.query(V, k=4)
    df = V[:, None] - V[np.array(sd)[j]]; df[..., 0] *= np.where(s < 3.2, .60, 1)[:, None]; d = np.linalg.norm(df, axis=2)      # head marks run lengthways
    wob = np.where(s < 3.6, .007, .016) * (np.sin(V @ [21, 9, 14]) + np.sin(V @ [-11, 24, 7]))
    rd = np.array(rd) * np.where(s[sd] < 1.1, .72, 1)
    sp = np.max(sstep(1.2, .85, (d + wob[:, None]) / np.array(rd)[j]), 1) * up[:, 0]
    lipz = V[:, 2] - mouth_z(s)                                                       # freckles along both lips
    A_ = np.nonzero((s > .25) & (s < 3.3) & (lipz > -.50) & (lipz < .24) & (np.abs(lipz) > .05) & (np.abs(y) > .55 * a * sstep(.5, .9, s)))[0]; fr = []
    for i in rng.permutation(A_)[:4000]:
        if all(np.linalg.norm(V[i] - V[k]) > .27 for k in fr): fr.append(i)
    fr = np.array(fr)[rng.random(len(fr)) < .70]; dd, jj = cKDTree(V[fr]).query(V)
    frk = .9 * sstep(1.2, .8, (dd + wob) / rng.uniform(.05, .10, len(fr))[jj]); sp = np.maximum(sp, frk)
    # the dark streaks behind the eye
    side = np.abs(y) > .35 * a; Q = np.c_[s, V[:, 2], 0 * s]; w2 = .016 * (np.sin(V @ [9, 3, 6]) + np.sin(V @ [4, 6, -10]))
    for pts, r in ((((1.86, 3.03), (2.25, 3.18), (2.85, 3.38)), .105), (((2.25, 2.76), (2.62, 2.90)), .06)):
        dd = np.min([cone(Q, (*p0, 0), (*p1, 0), r, r) for p0, p1 in zip(pts, pts[1:])], 0) + w2
        sp = np.maximum(sp * np.where(side, sstep(.05, .10, dd), 1), sstep(.02, -.02, dd) * side)
    for sgn in (1, -1):
        sp = sp * sstep(.34, .44, np.linalg.norm((V - place(2.82, 0, sgn * 1.44, .20)) * [1.3, 1, 1], axis=1))
    rn = rings(s); sb = .3 * s + .7 * np.interp(np.floor(rn) + .5, _rp, _rs)                 # bands break along the rings
    band = sstep(-.12, .12, np.sin((sb - 13.1) * 2 * np.pi / 1.15) + .25 * np.sin(y * 5 + s)) * tail[:, 0] * sstep(-.9, -.4, z / zb)
    c = mix(base, ink, np.maximum(sp, band)[:, None])
    c = mix(pin, c, sstep(.42, .85, dh)[:, None])
    lip = sstep(-.10, .10, V[:, 2] - mouth_z(s))
    c = mix(mix(whi, c, .12), c, np.where(s < 3.3, lip, 1)[:, None])
    c = mix(c, ink * 1.3, (frk * (1 - lip) * (s < 3.4))[:, None])
    return finish(V, c, ink, lin(192, 164, 144), lin(236, 226, 176))


def finish(V, c, ink, claw, rim):
    """what every colour morph shares: claws, nostrils, the rims of the eyes, the ears"""
    lin = lambda *c: (np.array(c) / 255.) ** 2.2
    mix = lambda p, q, t: p * (1 - t) + q * t
    for m in LIMBS:                                      # claws: horn-coloured
        for p in toe_paths(m):
            dr = unit((p[3] - p[2]) * [1, 1, 0]); t_ = (V - p[3]) @ dr
            c = mix(c, claw, (sstep(.05, .10, t_) * (np.linalg.norm(V - p[3], axis=1) < .32) * (np.abs((V - p[3]) @ [-dr[1], dr[0], 0]) < .07))[:, None])
    for sgn in (1, -1):                                  # nostrils: dark surround, pink inside
        n = place(.42, .16, sgn * .30, .22); dn = np.linalg.norm((V - n) / [1, 1, 1.1], axis=1)
        c = mix(c, ink * 1.6, (.6 * sstep(.19, .12, dn) * (V[:, 2] > n[2] - .05))[:, None]); c = mix(c, lin(158, 84, 84), sstep(.095, .06, dn)[:, None])
    for e in EYES:
        q = (V - e['c']) @ np.array([e['f'], e['u'], e['out']]).T; el, an, co = eye_opening(q); on = q[:, 2] > 0
        c = mix(c, c * .62, (np.exp(-((el - .100) / .020) ** 2) * on)[:, None])                  # the crease round the lids
        c = mix(c, rim, (sstep(.035, .015, el) * on)[:, None])
        c = mix(c, ink, (sstep(.475, .455, np.linalg.norm(q, axis=1)) * on)[:, None])
    for sgn in (1, -1):
        c = mix(lin(150, 70, 66), c, sstep(.85, 1.02, np.linalg.norm((V - place(2.81, 0, sgn * 1.44, .20)) / [.19, .36, .32], axis=1))[:, None])
    return np.clip(c, 0, 1)


def tangerine(V, N, hgt):
    """the tangerine morph: plain orange with paler knobs, a carrot tail, then lilac white with scattered black marks"""
    lin = lambda *c: (np.array(c) / 255.) ** 2.2
    mix = lambda p, q, t: p * (1 - t) + q * t
    s, ax, y, z, _ = axis_coords(V); a, zt, zb, _, _ = sec(np.clip(s, S0, S1)).T; dl, dh = limb_dist(V); rng = np.random.default_rng(21)
    body, deep, head, limb_, carrot = lin(194, 113, 12), lin(176, 88, 8), lin(196, 120, 34), lin(200, 126, 42), lin(188, 76, 12)
    whi, lil, ink = lin(224, 212, 200), lin(200, 193, 200), lin(30, 23, 22)
    def cloud(f, seed):                                                       # soft blotches, wavelength about 6 / f cm
        q = np.random.default_rng(seed); k = q.normal(size=(9, 3)); k /= np.linalg.norm(k, axis=1)[:, None]; return np.sin(V @ (k * f * q.uniform(.6, 1.5, (9, 1))).T + q.uniform(0, 6.3, 9)).sum(1) / 2.1
    c1, c2, c3 = cloud(2.2, 1), cloud(6, 2), cloud(11, 3)
    base = mix(body, deep, (.42 * sstep(-.6, 1.6, c1 + .4 * c2))[:, None])
    base = mix(base, lin(214, 134, 24), (.6 * np.exp(-(y / (.16 + .03 * c2)) ** 2) * (z > 0) * sstep(4.5, 6, s) * sstep(12, 10.5, s))[:, None])      # a lighter line down the back
    base = mix(base, lin(214, 140, 36), (.55 * sstep(.45, -.25, z / zb) * (s < 12))[:, None])                                                        # and lighter flanks
    base = mix(base, mix(head, deep, (.30 * sstep(0, 1.6, c1 + .5 * c2))[:, None]), sstep(4.2, 2.8, s)[:, None])
    base = mix(base, carrot, sstep(10.4, 13.2, s + .25 * c2)[:, None])
    wt = sstep(13.7, 15.1, s + .42 * c2 + .30 * c3); wt = np.maximum(wt, .7 * sstep(.6, 1.5, c3 + .5 * c2) * sstep(12.8, 13.6, s))                 # the orange breaks up into white
    base = mix(base, lil, wt[:, None])
    hd = sstep(3.9, 3.2, s); lipz = V[:, 2] - mouth_z(s)
    up = sstep(-.62, -.22, z / zb + .10 * c3); up = up * (1 - hd) + hd * sstep(.02, .20, lipz + .03 * c2)
    base = mix(whi, base, np.maximum(up, sstep(13.9, 14.4, s))[:, None])
    li = sstep(.34, .05, dl) * sstep(.70, 1.15, np.abs(y) / a) * sstep(-.03, .22, trunk(V)); base = mix(base, mix(limb_, body, .35), li[:, None])
    kn = .8 * sstep(.004, .035, hgt); base = mix(base, mix(lin(226, 166, 66), lin(222, 212, 206), wt[:, None]), kn[:, None])
    base = base * (1 + .05 * c3)[:, None]
    # tail marks: dots and short bars lying across, growing denser and joining towards the tip
    T = cKDTree(V); ok = np.nonzero((s > 13.6) & (s < 20.0) & (z / zb > -.75) & (wt > .5))[0]; left = np.ones(len(V), bool); sd, rd = [], []
    for i in rng.permutation(ok)[:60000]:
        if left[i]:
            r = rng.choice([.06, .10, .15, .19], p=[.25, .3, .3, .15]) * rng.uniform(.85, 1.15) * np.interp(s[i], [14, 17, 20], [1, .95, .6]); sd.append(i); rd.append(r); n = rng.choice([0, 1, 2], p=[.45, .35, .2]); o = np.array([rng.normal() * .35, rng.normal(), rng.normal()]); o /= np.linalg.norm(o)
            for k in range(1, n + 1): sd.append(T.query(V[i] + o * r * 1.35 * k)[1]); rd.append(r * rng.uniform(.65, .95))
            left[T.query_ball_point(V[i], r * 2.1 + .17)] = False
    d, j = cKDTree(V[sd]).query(V, k=4); q = V[:, None] - V[np.array(sd)[j]]; q[..., 0] *= 1.35
    sp = np.max(sstep(1.15, .88, (np.linalg.norm(q, axis=2) + .014 * c3[:, None]) / np.array(rd)[j]), 1) * sstep(-.85, -.6, z / zb) * (s > 13)
    sp = np.maximum(sp, sstep(20.0, 20.1, s + .05 * c3))
    # a few dark specks: lips, and faint smudges on the crown
    A_ = np.nonzero((s > .75) & (s < 2.4) & (np.abs(lipz) < .20) & (np.abs(lipz) > .05) & (np.abs(y) > .55 * a * sstep(.5, .9, s)))[0]; fr = []
    for i in rng.permutation(A_)[:3000]:
        if all(np.linalg.norm(V[i] - V[k]) > .34 for k in fr): fr.append(i)
    fr = np.array(fr)[rng.random(len(fr)) < .55]; dd, jj = cKDTree(V[fr]).query(V); sp = np.maximum(sp, .8 * sstep(1.2, .8, (dd + .008 * c3) / rng.uniform(.035, .075, len(fr))[jj]))
    c = mix(base, lin(126, 84, 40), (.16 * sstep(.35, 1.5, c2 + .5 * c3) * sstep(3.0, 2.2, s) * sstep(0, .3, z))[:, None])
    c = mix(c, ink, sp[:, None])
    foot = mix(lin(196, 124, 72), lin(218, 188, 170), sstep(.55, .15, V[:, 2])[:, None] * sstep(.22, .55, dh)[:, None])
    c = mix(foot, c, sstep(.45, 1.0, dh)[:, None])
    return finish(V, c, ink, lin(196, 170, 150), lin(232, 186, 92))


if __name__ == '__main__':
    os.makedirs(OUT, exist_ok=True); t0 = time.time()
    V, F = build()
    V, F, n = biggest(V, F)
    N = normals(V, F)
    h, k = tubercles(V, F, N); C, C2 = paint(V, N, h), tangerine(V, N, h); np.savez(os.path.join(OUT, 'paint.npz'), V=V, N=N, h=h)
    from scipy.sparse import coo_matrix
    A = coo_matrix((np.ones(len(F) * 3), (F.ravel(), np.roll(F, 1, 1).ravel())), shape=(len(V),) * 2).tocsr(); A = A + A.T
    A = A.multiply(1 / np.asarray(A.sum(1))).tocsr()
    Ns = N
    for _ in range(12):                            # push along calm normals, or knobs in folds collide
        Ns = .5 * Ns + .5 * (A @ Ns)
    Ns /= np.linalg.norm(Ns, axis=1, keepdims=True)
    V = V + Ns * (h * np.clip(np.sum(N * Ns, 1) * 2.5 - 1.5, 0, 1))[:, None]
    for _ in range(2):
        V = .6 * V + .4 * (A @ V)
    print(k, 'tubercles')
    np.savez(os.path.join(OUT, 'sculpt.npz'), open_a=_pa, open_r=_pr, corners=[CF, CR], V=V, F=F, C=C.astype('f4'), C2=C2.astype('f4'), eye_f=[e['f'] for e in EYES], eye_c=[e['c'] for e in EYES], eye_out=[e['out'] for e in EYES], eye_u=[e['u'] for e in EYES], eye_r=R_EYE)
    print(f'{len(V)} verts {len(F)} tris, {n} pieces, z min {V[:, 2].min():.2f}, {time.time() - t0:.0f} s')
