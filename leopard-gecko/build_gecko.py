"""Leopard gecko (Eublepharis macularius), fitted to a side-view photo.

reference/side_photo.jpg is the fitting target: the model is seen through the same camera
(photo_fit.py) and its outline is fitted column by column to the photo's outline; the eye,
mouth line, ear, legs and every dark spot on the visible side are placed where the photo
has them, and the ground colour is sampled from the photo's pixels. What the photo cannot
show (far side, belly, the tail that curls toward the camera) is completed by symmetry and
from the other reference photos. Units: cm. Output: leopard_gecko.glb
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


def spine(s):
    s = np.asarray(s, float)
    return np.stack([np.interp(s, _sf, _cx), np.interp(s, _sf, _cy), ZC(s)], -1)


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


def near_theta(s, y_px):
    """loft angle on the camera side whose projected point lands on photo row y_px"""
    th = np.linspace(np.pi * .5, np.pi * 1.5, 721)
    v = (th + np.pi / 2) / (2 * np.pi)
    P, c, sn = body_raw(np.full(len(v), s), v)
    _, y, d = PF.project(P)
    # visible half only: the part facing the camera
    i = np.argmin(np.abs(y - y_px) - 1e-3 * d)
    return th[i]


def px_to_s(x):
    return (x - PF.XS) * PF.K


# eye, mouth line and ear opening read off the photo
EYE_PX = (52.0, 29.0)
EYE_R = 6.0 * PF.K
EYE_S = px_to_s(EYE_PX[0])
EYE_TH = near_theta(EYE_S, EYE_PX[1] + 1.0)
EYE_SIN = math.sin(EYE_TH)
_lip_px = [(29.5, 35.5), (34, 37.5), (42, 39.2), (50, 40.4), (58, 41.8), (64, 43.0), (68, 43.2)]
LIP = pchip([(px_to_s(x), math.sin(near_theta(px_to_s(x), y))) for x, y in _lip_px])
LIP_END = px_to_s(68)
EAR_S, EAR_SIN = px_to_s(76.5), math.sin(near_theta(px_to_s(76.5), 38.5))
print(f'  eye at s={EYE_S:.2f} sin={EYE_SIN:.2f}, mouth corner s={LIP_END:.2f}, ear s={EAR_S:.2f}')


def lip(s):
    return LIP(np.clip(s, px_to_s(29.5), LIP_END))


def body_disp(s, c, sn):
    """outward displacement (cm): lip groove, eye mounds, ear pits, nostrils"""
    d = np.zeros_like(s)
    side = np.abs(c)
    L = lip(s)
    on = smooth(.04, .25, s) * smooth(LIP_END + .1, LIP_END - .1, s)
    d -= .01 * on * np.exp(-((sn - L) / .035) ** 2) * (side > .2)
    d += .035 * np.exp(-((s - EYE_S) / .42) ** 2 - ((sn - EYE_SIN) / .32) ** 2)
    d -= .045 * np.exp(-((s - EAR_S) / .09) ** 2 - ((sn - EAR_SIN) / .09) ** 2) * smooth(.5, .8, side)
    return d


def body_eval(u, v):
    s = np.clip(u, 0, 1) * LEN
    P0, c, sn = body_raw(s, v)
    e = 1.2e-2
    Pa, _, _ = body_raw(np.clip(s + e, 1e-3, LEN - 1e-3), v)
    Pb, _, _ = body_raw(np.clip(s - e, 1e-3, LEN - 1e-3), v)
    Pc, _, _ = body_raw(s, v + e)
    Pd, _, _ = body_raw(s, v - e)
    N = unit(np.cross(Pa - Pb, Pc - Pd))
    N = N * np.sign(np.sum(N * (P0 - spine(s)), -1) + 1e-12)[:, None]
    T, _, _ = frame(s)
    N = np.where((s < .01)[:, None], -T, N)
    N = np.where((s > LEN - .01)[:, None], T, N)
    P = P0 + body_disp(s, c, sn)[:, None] * N
    return P, dict(s=s, c=c, sn=sn, dors=spow(sn, .8))



# ---------------------------------------------------------------- tubes (legs, toes)
def catmull(pts, n=400):
    pts = np.asarray(pts, float)
    P = np.vstack([2 * pts[0] - pts[1], pts, 2 * pts[-1] - pts[-2]])
    out = []
    for i in range(1, len(P) - 2):
        p0, p1, p2, p3 = P[i - 1], P[i], P[i + 1], P[i + 2]
        t = np.linspace(0, 1, n, endpoint=False)[:, None]
        out.append(.5 * ((2 * p1) + (-p0 + p2) * t + (2 * p0 - 5 * p1 + 4 * p2 - p3) * t * t + (-p0 + 3 * p1 - 3 * p2 + p3) * t ** 3))
    out.append(P[-2][None])
    return np.vstack(out)


class Tube:
    def __init__(self, pts, rad, flat=None, up=(0, 0, 1), cap0=.15, cap1=.2, kind='limb', side=1):
        C = catmull(pts)
        seg = np.linalg.norm(np.diff(C, axis=0), axis=1)
        L = np.concatenate([[0], np.cumsum(seg)])
        self.length = L[-1]
        self.t = L / L[-1]
        self.C = C
        T = unit(np.gradient(C, axis=0))
        # rotation-minimising frame
        Nn = np.zeros_like(C)
        n0 = np.asarray(up, float)
        n0 = unit(n0 - T[0] * np.dot(n0, T[0]))
        Nn[0] = n0
        for i in range(1, len(C)):
            v1 = C[i] - C[i - 1]
            c1 = v1 @ v1
            if c1 < 1e-16:
                Nn[i] = Nn[i - 1]
                continue
            rL = Nn[i - 1] - (2 / c1) * (v1 @ Nn[i - 1]) * v1
            tL = T[i - 1] - (2 / c1) * (v1 @ T[i - 1]) * v1
            v2 = T[i] - tL
            c2 = v2 @ v2
            Nn[i] = rL - (2 / c2) * (v2 @ rL) * v2 if c2 > 1e-16 else rL
        self.T, self.N = T, unit(Nn)
        self.Bn = np.cross(T, self.N)
        self.rad = pchip(rad)
        self.flat = pchip(flat) if flat else (lambda t: np.ones_like(t))
        self.cap0, self.cap1 = cap0, cap1
        self.kind, self.side = kind, side

    def raw(self, u, v):
        u = np.clip(u, 0, 1)
        idx = lambda arr: np.stack([np.interp(u, self.t, arr[:, k]) for k in range(3)], -1)
        C, N, Bn = idx(self.C), unit(idx(self.N)), unit(idx(self.Bn))
        L = self.length
        g = np.sqrt(np.clip(1 - (1 - np.clip(u * L / self.cap0, 0, 1)) ** 2, 0, 1)) * \
            np.sqrt(np.clip(1 - (1 - np.clip((1 - u) * L / self.cap1, 0, 1)) ** 2, 0, 1))
        r = self.rad(u) * g
        th = 2 * np.pi * v
        f = self.flat(u)
        return C + (r * np.cos(th))[:, None] * Bn * (1 / np.sqrt(f))[:, None] + (r * np.sin(th) * np.sqrt(f))[:, None] * N

    def eval(self, u, v):
        e = 1e-3
        P = self.raw(u, v)
        uu = np.clip(u, 2e-3, 1 - 2e-3)
        Nm = unit(np.cross(self.raw(uu + e, v) - self.raw(uu - e, v), self.raw(uu, v + e) - self.raw(uu, v - e)))
        return P, dict(u=u, N=Nm)




# ---------------------------------------------------------------- legs, placed from the photo
# Joints of the camera-side legs in photo pixels, with a lateral offset (cm) the photo cannot
# show; the far legs mirror them (the far front leg is a step ahead, as in the photo).
def joints(px, lat):
    return [PF.unproject(x, y, Y) for (x, y), Y in zip(px, lat)]


def leg_set(px, lat, toe_tips, toe_dy, palm_z, rad, toe_rad, mirror=False, kind='arm'):
    J = joints(px, lat)
    J[-1][2] = palm_z
    palm = J[-1]
    tips = []
    for (tx, ty), dy in zip(toe_tips, toe_dy):
        dX = -(tx - px[-1][0]) * PF.K
        tips.append(palm + np.array([dX, dy, 0]))
    if mirror:
        J = [j * [1, -1, 1] for j in J]
        tips = [t * [1, -1, 1] for t in tips]
        palm = J[-1]
    limb = Tube(J, rad, flat=[(0, 1), (.75, 1.1), (1, 1.9)], cap0=.25, cap1=.14, kind=kind)
    ts = []
    for tp in tips:
        d = unit((tp - palm) * [1, 1, 0])
        Lk = np.linalg.norm((tp - palm)[:2])
        base = palm + d * .06
        pts = [base + [0, 0, .02], base + d * Lk * .35 + [0, 0, .03], base + d * Lk * .75 + [0, 0, -.015],
               base + d * Lk + [0, 0, -.045]]
        ts.append(Tube(pts, toe_rad, flat=[(0, 1.5), (.85, 1.25), (1, 1.4)], cap0=.05, cap1=.02, kind='toe'))
    return limb, ts


# lateral offsets: shoulder/hip inside the body, elbow/knee out to the side, hand/foot further out
def lat_at(s, extra):
    return float(A(s)) + extra


S_SH, S_HP = px_to_s(104), px_to_s(168)
FRONT = dict(px=[(104, 58), (102, 70), (94, 83), (90, 90)],
             lat=[lat_at(S_SH, -.55), lat_at(S_SH, .7), lat_at(S_SH, 1.0), lat_at(S_SH, 1.1)],
             toe_tips=[(79, 88), (83, 93), (88, 95), (95, 94), (99, 90)], toe_dy=[-.32, .02, .3, .5, .55],
             palm_z=.11, rad=[(0, .62), (.3, .52), (.55, .44), (.8, .28), (1, .2)],
             toe_rad=[(0, .072), (.35, .06), (.7, .05), (.85, .043), (.93, .03), (1, .012)], kind='arm')
# the far front leg is a step ahead of the near one; its joints are read on the photo too
FRONT_FAR_PX = [(98, 58), (82, 65), (73, 74), (68, 78)]
HIND = dict(px=[(170, 57), (171, 70), (169, 85), (166, 91)],
            lat=[lat_at(S_HP, -.6), lat_at(S_HP, .9), lat_at(S_HP, 1.2), lat_at(S_HP, 1.3)],
            toe_tips=[(152, 89), (158, 94), (166, 96), (174, 94), (178, 91)], toe_dy=[-.3, .15, .45, .52, .38],
            palm_z=.12, rad=[(0, .75), (.3, .6), (.58, .48), (.82, .3), (1, .21)],
            toe_rad=[(0, .078), (.35, .064), (.7, .053), (.85, .045), (.93, .032), (1, .012)], kind='leg')

limbs, toes, limb_near = [], [], []
for spec in (FRONT, HIND):
    for mirror in (False, True):
        sp = dict(spec)
        if mirror and spec is FRONT:
            # unproject the far leg's joints on the far side, then mirror back so leg_set can mirror them
            dx = FRONT_FAR_PX[-1][0] - spec['px'][-1][0]
            sp['px'] = [(x, y) for x, y in FRONT_FAR_PX]
            Yf = [-y for y in spec['lat']]
            J = [PF.unproject(x, y, Y) for (x, y), Y in zip(FRONT_FAR_PX, Yf)]
            # leg_set works on near-side pixels: re-project the far joints as if mirrored to the near side
            sp['px'] = [tuple(np.array(PF.project(j * [1, -1, 1])[:2]).tolist()) for j in J]
            sp['toe_tips'] = [(x + dx, y) for x, y in spec['toe_tips']]
        l, ts = leg_set(**sp, mirror=mirror)
        limbs.append(l)
        toes += ts
        limb_near.append(not mirror)


# ---------------------------------------------------------------- eyes and eyelids
def eye_setup(side):
    th = EYE_TH if side == 'near' else np.pi - EYE_TH
    v = np.array([(th + np.pi / 2) / (2 * np.pi)])
    s = np.array([EYE_S])
    P, info = body_eval(s / LEN, v)
    e = 1e-3
    Pa, _ = body_eval((s + e) / LEN, v)
    Pc, _ = body_eval(s / LEN, v + e)
    N = unit(np.cross(Pa - P, Pc - P))[0]
    if np.dot(N, P[0] - spine(s)[0]) < 0:
        N = -N
    T, Lat, Up = frame(s)
    ax = unit(N + .2 * (-T[0]))
    alpha = math.radians(64)
    ctr = P[0] - ax * EYE_R * math.cos(alpha) - ax * (.1 if side == 'far' else 0)
    up = unit(Up[0] - ax * np.dot(Up[0], ax))
    return ctr, ax, up, alpha


class Eye:
    kind = 'eye'

    def __init__(self, side):
        self.c, self.ax, self.up, self.alpha = eye_setup(side)
        self.rt = np.cross(self.up, self.ax)
        self.side = side

    def local(self, u, v):
        th = np.clip(u, 0, 1) * np.pi
        ph = 2 * np.pi * v
        return np.sin(th) * np.cos(ph), np.sin(th) * np.sin(ph), np.cos(th)

    def eval(self, u, v):
        x, y, z = self.local(u, v)
        d = x[:, None] * self.rt + y[:, None] * self.up + z[:, None] * self.ax
        return self.c + EYE_R * d, dict(x=x, y=y, z=z)


class Lid:
    kind = 'lid'

    def __init__(self, eye):
        self.e = eye

    def eval(self, u, v):
        e = self.e
        a = e.alpha - math.radians(4)
        ph = 2 * np.pi * u
        ring = np.cos(ph)[:, None] * e.rt + np.sin(ph)[:, None] * e.up
        # ring centre line on the eyeball surface; the tube section bulges outward
        cl = e.c + EYE_R * 1.02 * (math.sin(a) * ring + math.cos(a) * e.ax)
        rn = unit(math.sin(a) * ring + math.cos(a) * e.ax)       # outward from eyeball
        tg = unit(math.cos(a) * ring - math.sin(a) * e.ax)       # pointing away from the pupil
        th = 2 * np.pi * v
        r = .065
        P = cl + r * (np.cos(th)[:, None] * tg * 1.15 + np.sin(th)[:, None] * rn)
        N = unit(np.cos(th)[:, None] * tg + 1.25 * np.sin(th)[:, None] * rn)
        return P, dict(N=N, th=th)




eyes = [Eye('near'), Eye('far')]
lids = [Lid(e) for e in eyes]


def part_eval(kind, obj, u, v):
    if kind == 'body':
        return body_eval(u, v)
    return obj.eval(u, v)


# ---------------------------------------------------------------- what the camera sees
def visible_map():
    """for every photo pixel, the model point nearest the camera: (part, params, point)"""
    best_d = np.full((PF.PH, PF.PW), -1e9)
    who = np.full((PF.PH, PF.PW), -1, int)        # -1 none, 0 body, 1+i near limb i, 100 eye/toe (occluder)
    par = np.zeros((PF.PH, PF.PW, 3))

    def splat(P, tag, p3):
        x, y, d = PF.project(P)
        xi, yi = np.floor(x).astype(int), np.floor(y).astype(int)
        ok = (xi >= 0) & (xi < PF.PW) & (yi >= 0) & (yi < PF.PH)
        xi, yi, d, p3 = xi[ok], yi[ok], d[ok], p3[ok]
        o = np.lexsort((d, yi * PF.PW + xi))
        key = (yi * PF.PW + xi)[o]
        last = np.r_[key[1:] != key[:-1], True]
        o = o[last]
        xi, yi, d, p3 = xi[o], yi[o], d[o], p3[o]
        better = d > best_d[yi, xi]
        xi, yi = xi[better], yi[better]
        best_d[yi, xi] = d[better]
        who[yi, xi] = tag if np.isscalar(tag) else tag[better]
        par[yi, xi] = p3[better]

    su = np.linspace(0, min(1, (PF.S_TB + 1.5) / LEN), 1500)
    for chunk in np.array_split(su, 6):
        U, V = np.meshgrid(chunk, np.linspace(0, 1, 420, endpoint=False), indexing='ij')
        P, info = body_eval(U.ravel(), V.ravel())
        splat(P, 0, np.stack([info['s'], info['sn'], info['c']], -1))
    for i, t in enumerate(limbs):
        U, V = np.meshgrid(np.linspace(0, 1, 300), np.linspace(0, 1, 120, endpoint=False), indexing='ij')
        P, info = t.eval(U.ravel(), V.ravel())
        splat(P, 1 + i, np.stack([U.ravel(), V.ravel(), info['N'][:, 2]], -1))
    for obj in toes + eyes + lids:
        U, V = np.meshgrid(np.linspace(0, 1, 60), np.linspace(0, 1, 40, endpoint=False), indexing='ij')
        P, _ = obj.eval(U.ravel(), V.ravel())
        splat(P, 100, np.zeros((P.shape[0], 3)))
    return who, par, best_d


os.makedirs(os.path.join(HERE, 'renders'), exist_ok=True)
print('mapping the photo onto the model…')
WHO, PAR, DEPTH = visible_map()
SPOT_PX, DARK = PF.spots()
dark_wide = ndimage.binary_dilation(DARK, iterations=1)
yy, xx = np.mgrid[0:PF.PH, 0:PF.PW]
eye_zone = ((xx - EYE_PX[0]) ** 2 + (yy - EYE_PX[1]) ** 2) < 6.5 ** 2
sample_ok = PF.MASK & ~dark_wide & ~eye_zone & (xx < PF.X_TB)
sample_ok &= ndimage.binary_erosion(PF.MASK, iterations=2)
sample_ok &= ~(PF.PHOTO[..., 2] > PF.PHOTO[..., 0] - .02)     # bluish = sky in the pixel

# ground colour of the body: photo pixels binned by (station, height on the side)
S_BINS = np.arange(0, PF.S_TB + .35, .1)
SN_BINS = np.linspace(-1, 1, 21)


def color_grid(keys_a, keys_b, cols, bins_a, bins_b, sigma):
    """mean photo colour per bin, smoothed by normalised convolution (sparse bins borrow from neighbours)"""
    na, nb = len(bins_a), len(bins_b)
    ia = np.clip(np.round(np.interp(keys_a, bins_a, np.arange(na))).astype(int), 0, na - 1)
    ib = np.clip(np.round(np.interp(keys_b, bins_b, np.arange(nb))).astype(int), 0, nb - 1)
    # skin ground colour: in each bin keep the lighter half of the pixels (the rest is pattern or shade)
    lum = cols.mean(-1)
    key = ia * nb + ib
    med = np.zeros(na * nb)
    for k in np.unique(key):
        med[k] = np.percentile(lum[key == k], 65)
    keep = lum >= med[key] - 1e-6
    ia, ib, cols = ia[keep], ib[keep], cols[keep]
    acc = np.zeros((na, nb, 3)); cnt = np.zeros((na, nb))
    np.add.at(acc, (ia, ib), cols)
    np.add.at(cnt, (ia, ib), 1)
    out = np.zeros_like(acc)
    for sg in (sigma, tuple(x * 3 for x in sigma), tuple(x * 9 for x in sigma)):
        w = ndimage.gaussian_filter(cnt, sg, mode='nearest')
        a = np.stack([ndimage.gaussian_filter(acc[..., k], sg, mode='nearest') for k in range(3)], -1)
        fill = (out.sum(-1) == 0) & (w > 1e-3)
        out[fill] = a[fill] / w[fill][:, None]
    return out


m = sample_ok & (WHO == 0)
BODY_COL = color_grid(PAR[m][:, 0], PAR[m][:, 1], PF.PHOTO[m], S_BINS, SN_BINS, (2.2, 1.2))
CORR = os.path.join(HERE, 'reference', 'color_corr.npz')
corr = np.load(CORR) if os.path.exists(CORR) else None
BODY_RAW = BODY_COL.copy()
CORR_BODY = np.ones_like(BODY_COL)
if corr is not None and corr['body'].shape == BODY_COL.shape:
    CORR_BODY = corr['body']
    BODY_COL = np.clip(BODY_COL * corr['body'], 0, 1)
BODY_COL = np.stack([ndimage.gaussian_filter(BODY_COL[..., k], (1.6, .6), mode='nearest') for k in range(3)], -1)
np.savez_compressed(os.path.join(HERE, 'renders', 'photo_map.npz'), who=WHO, par=PAR, ok=sample_ok)
U_BINS = np.linspace(0, 1, 25)
NZ_BINS = np.linspace(-1, 1, 11)
LIMB_COL, LIMB_RAW, LIMB_CORR = {}, {}, {}
for i, t in enumerate(limbs):
    if not limb_near[i]:
        continue
    m = sample_ok & (WHO == 1 + i)
    LIMB_COL[i] = color_grid(PAR[m][:, 0], PAR[m][:, 2], PF.PHOTO[m], U_BINS, NZ_BINS, (1.5, 1.2))
    LIMB_RAW[i] = LIMB_COL[i].copy()
    LIMB_CORR[i] = np.ones_like(LIMB_COL[i])
    if corr is not None and f'limb{i}' in corr:
        LIMB_CORR[i] = corr[f'limb{i}']
        LIMB_COL[i] = np.clip(LIMB_COL[i] * corr[f'limb{i}'], 0, 1)
    LIMB_RAW[i + 1], LIMB_CORR[i + 1] = LIMB_RAW[i], LIMB_CORR[i]
    LIMB_COL[i + 1] = LIMB_COL[i]           # the mirrored leg that follows it


def lookup(grid, bins_a, bins_b, a, b):
    fa = np.interp(a, bins_a, np.arange(len(bins_a)))
    fb = np.interp(b, bins_b, np.arange(len(bins_b)))
    return np.stack([ndimage.map_coordinates(grid[..., k], [fa, fb], order=1, mode='nearest') for k in range(3)], -1)


# spots: every dark blob of the photo, moved onto the surface it lies on
body_sp, limb_sp = [], {i: [] for i in range(len(limbs))}
for cx, cy, r in SPOT_PX:
    xi, yi = int(cx), int(cy)
    w = WHO[yi, xi]
    rc = r * PF.K
    if w == 0:
        s, sn, c = PAR[yi, xi]
        th = math.atan2(sn, c)
        body_sp.append((s, th, rc, 0))
        if c < -.3 and s > 3.6:
            # the hidden side gets the same kind of spot, a little displaced so the two sides differ
            body_sp.append((s + rng.uniform(-.25, .25), math.pi - th + rng.uniform(-.08, .08), rc * rng.uniform(.85, 1.1), 1))
        elif c < -.3:
            body_sp.append((s + rng.uniform(-.06, .06), math.pi - th, rc, 1))
    elif 1 <= w < 100:
        u, v, nz = PAR[yi, xi]
        limb_sp[w - 1].append((u, v, rc))
        limb_sp[w].append((u, (.5 - v) % 1, rc))
print(f'  {len(SPOT_PX)} spots in the photo -> {len(body_sp)} on the body, '
      f'{sum(len(v) for v in limb_sp.values())} on the legs')


def to3d_body(lst):
    a = np.array(lst)
    v = ((a[:, 1] + np.pi / 2) / (2 * np.pi)) % 1
    P, _ = body_eval(a[:, 0] / LEN, v)
    return P, a[:, 2]


SPOTS = {'body': to3d_body(body_sp)}
for i, t in enumerate(limbs):
    if limb_sp[i]:
        a = np.array(limb_sp[i])
        P, _ = t.eval(a[:, 0], a[:, 1])
        SPOTS[('limb', i)] = (P, a[:, 2])
TREES = {k: cKDTree(v[0]) for k, v in SPOTS.items()}


def spot_field(group, P):
    if group not in SPOTS:
        return np.zeros(len(P))
    C, R = SPOTS[group]
    k = min(4, len(C))
    w = np.stack([fbm(P * 2.3 + o) for o in (0, 31.7, 77.1)], -1) - .5
    Pw = P + .05 * w
    dist, ii = TREES[group].query(Pw, k=k)
    dist, ii = dist.reshape(len(P), k), ii.reshape(len(P), k)
    f = np.min(dist / R[ii], axis=1)
    f += .35 * (fbm(P * 9.0 + 5) - .5)
    return smooth(1.08, .9, f)


# ---------------------------------------------------------------- tubercles (bump map)
def dart(P, spacing, keep):
    acc, cell, grid = [], spacing.max(), {}
    for i in np.nonzero(keep)[0]:
        p = P[i]
        key = tuple((p // cell).astype(int))
        ok = True
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                for dz in (-1, 0, 1):
                    for j in grid.get((key[0] + dx, key[1] + dy, key[2] + dz), ()):
                        if np.sum((P[j] - p) ** 2) < (max(spacing[i], spacing[j])) ** 2:
                            ok = False
                            break
                    if not ok:
                        break
                if not ok:
                    break
            if not ok:
                break
        if ok:
            acc.append(i)
            grid.setdefault(key, []).append(i)
    return np.array(acc, int)


def make_tubercles():
    out = {}
    n = 260000
    u, v = rng.random(n), rng.random(n)
    P, info = body_eval(u, v)
    s, d = info['s'], info['dors']
    sp = np.where(s < 3.4, .085, .15) * (1 - .45 * smooth(15, 23, s))
    keep = (d > -.45) & (s < PF.S_TB + .5)
    idx = dart(P, sp, keep)
    R = sp[idx] * rng.uniform(.33, .42, len(idx)) * (.6 + .4 * smooth(-.45, .2, d[idx]))
    out['body'] = (P[idx], R)
    Ps, Rs = [], []
    for t in limbs:
        uu, vv = rng.random(30000), rng.random(30000)
        P, info = t.eval(uu, vv)
        keep = (info['N'][:, 2] > -.3) & (uu < .8)
        idx = dart(P, np.full(len(uu), .1), keep)
        Ps.append(P[idx]); Rs.append(np.full(len(idx), .036))
    out['limb'] = (np.vstack(Ps), np.concatenate(Rs))
    return out


print('tubercles…')
TUB = make_tubercles()
TTREES = {k: cKDTree(v[0]) for k, v in TUB.items()}


def tub_field(group, P):
    C, R = TUB[group]
    dist, ii = TTREES[group].query(P, k=3)
    h = np.zeros(len(P))
    for k in range(3):
        x = np.clip(dist[:, k] / R[ii[:, k]], 0, 1)
        h = np.maximum(h, (1 - x * x) ** 2 * R[ii[:, k]] / .05)
    return h


def srgb(c):
    return np.array(c, float) / 255


def mix(a, b, t):
    t = np.asarray(t)[..., None] if np.ndim(t) else t
    return a * (1 - t) + b * t


# colours measured on the photo
def photo_median(mask):
    return np.median(PF.PHOTO[mask], axis=0)


SPOT_COL = np.percentile(PF.PHOTO[DARK], 15, axis=0)
TAIL_W = srgb((236, 234, 241))
TAIL_K = srgb((30, 28, 33))
PINK = srgb((240, 210, 196))
CLAW = srgb((92, 80, 78))
TAIL_BASE = lookup(BODY_COL, S_BINS, SN_BINS, np.array([PF.S_TB - .1]), np.array([.2]))[0]

# tail bands past the photo's profile: phase along the tail, band length following the tail's girth
_ts = Prof.grid
_period = .62 + .95 * B(_ts)
_phase = np.concatenate([[0], np.cumsum(np.diff(_ts) / _period[1:])])
S_BAND0 = PF.S_TB + .2
_phase -= np.interp(S_BAND0, _ts, _phase)


def tail_pattern(s, P, d):
    ph = np.interp(s, _ts, _phase) + .18 * (fbm(P * 3.1 + 11) - .5)
    k = smooth(.07, .0, np.abs((ph % 1.0) - .3) - .26) * (ph > -.05)
    col = mix(TAIL_W, TAIL_K, k * (.85 + .15 * smooth(-.6, .2, d)))
    # orange flush at the base of the tail, fading over the first bands
    fl = smooth(PF.S_TB + 2.2, PF.S_TB - .2, s) * smooth(-.5, .3, d)
    col = mix(col, mix(TAIL_BASE, TAIL_K, k * .9), fl * (1 - k * .6))
    return col


# ---- the photo itself, projected through its camera onto what that camera sees
PH_IN = ndimage.binary_erosion(PF.MASK, iterations=1) & ~eye_zone & (xx < PF.X_TB - 1)
PH_IN &= ~(PF.PHOTO[..., 2] > PF.PHOTO[..., 0] - .02)
VIEW = np.array([0, PF.CE, PF.SE])                 # toward the camera


_VALID = {}


def valid_map(tag):
    """soft map of photo pixels that show part `tag`, shrunk a little from its edges"""
    if tag not in _VALID:
        m = (PH_IN & (WHO == tag)).astype(float)
        m = ndimage.gaussian_filter(m, .8)
        _VALID[tag] = smooth(.55, .95, m)
    return _VALID[tag]


DEPTH_S = ndimage.gaussian_filter(np.where(DEPTH > -1e8, DEPTH, 0), .6)


def photo_at(P, N, tag):
    x, y, d = PF.project(P)
    if tag < 0:
        return np.zeros((len(P), 3)), np.zeros(len(P))
    vm = ndimage.map_coordinates(valid_map(tag), [y - .5, x - .5], order=1, mode='constant', cval=0)
    dd = ndimage.map_coordinates(DEPTH_S, [y - .5, x - .5], order=1, mode='nearest')
    w = vm * smooth(.16, .07, np.abs(dd - d)) * smooth(.3, .55, N @ VIEW)
    col = np.stack([ndimage.map_coordinates(PF.PHOTO[..., k], [y - .5, x - .5], order=3, mode='nearest')
                    for k in range(3)], -1)
    return np.clip(col, 0, 1), w


def photo_layer(P, N, tag, mirror_tag, ground_raw, corrf):
    """photo colour (direct, or from the mirrored point on the hidden side), colour-corrected,
    with its dark marks sharpened into crisp spots"""
    c1, w1 = photo_at(P, N, tag)
    if mirror_tag is not None:
        M = np.array([1, -1, 1])
        c2, w2 = photo_at(P * M, N * M, mirror_tag)
        tot = w1 + w2 + 1e-6
        col = (c1 * w1[:, None] + c2 * w2[:, None]) / tot[:, None]
        w = np.maximum(w1, w2)
    else:
        col, w = c1, w1
    rel = col.mean(-1) / (ground_raw.mean(-1) + 1e-3)
    k = smooth(.67, .55, rel)
    col = np.clip(col * corrf, 0, 1)
    col = mix(col, SPOT_COL, k * .85)
    return col, w


def shade(kind, obj, P, info, key=None):
    n = len(P)
    if kind == 'body':
        s, d, c, sn = info['s'], info['dors'], info['c'], info['sn']
        # the photo barely sees the crown of the head: carry the upper side's colour over it
        sn_c = np.where(s < 4.5, np.minimum(sn, .42 + .4 * smooth(3.5, 4.5, s)), sn)
        # the snout's front and top: the photo shows only its side, so take the colour from just behind
        s_c = np.where(sn_c > -.1, np.maximum(s, .55), s)
        base = lookup(BODY_COL, S_BINS, SN_BINS, s_c, sn_c)
        # at the very tip every height on the side meets in one point: give it one colour
        tipc = lookup(BODY_COL, S_BINS, SN_BINS, np.full(n, .7), np.full(n, .25))
        base = mix(base, tipc, smooth(.5, .15, s) * smooth(-.6, -.2, sn))
        # belly underside: the photo never sees it, keep it pale
        base = mix(base, mix(base, srgb((238, 230, 228)), .6), smooth(-.55, -.85, sn))
        wt = smooth(PF.S_TB - .1, PF.S_TB + .3, s)
        base = mix(base, tail_pattern(s, P, d), wt)
        Tt, _, _ = frame(s)
        Nb = unit(P - spine(s) - Tt * np.clip(.35 - s, 0, None)[:, None] * 2)
        pc, pw = photo_layer(P, Nb, 0, 0, lookup(BODY_RAW, S_BINS, SN_BINS, s, sn_c),
                             lookup(CORR_BODY, S_BINS, SN_BINS, s, sn_c))
        pw = pw * (1 - wt) * smooth(.2, .55, s)     # the tip's front is not in the photo: no streaks across it
        spot = spot_field('body', P) * (1 - wt) * (1 - pw)
        col = mix(base, SPOT_COL, spot)
        col = mix(col, pc, pw)
        spot = np.maximum(spot, pw * smooth(.5, .2, pc.mean(-1)))
        L = lip(s)
        on = smooth(.06, .3, s) * smooth(LIP_END + .05, LIP_END - .15, s)
        col = mix(col, srgb((120, 86, 84)), on * np.exp(-((sn - L) / .03) ** 2) * (np.abs(c) > .2) * .8 * (1 - .6 * pw))
        ear = np.exp(-((s - EAR_S) / .08) ** 2 - ((sn - EAR_SIN) / .08) ** 2) * smooth(.5, .8, np.abs(c))
        col = mix(col, srgb((70, 50, 50)), smooth(.3, .7, ear))
        nos = np.exp(-((s - .17) / .04) ** 2 - ((sn - .5) / .09) ** 2) * smooth(.15, .35, np.abs(c))
        col = mix(col, srgb((60, 45, 45)), smooth(.35, .8, nos))
        h = tub_field('body', P) * .026 * smooth(.15, .45, s)
        ring = smooth(PF.S_TB - .5, PF.S_TB + .5, s) * (.5 + .5 * np.cos(2 * np.pi * (s - 11.6) / .3)) ** 6 * smooth(23.5, 20, s)
        h -= ring * .012
        col = mix(col, np.clip(col * 1.12 + .03, 0, 1), smooth(.004, .02, h) * smooth(-.3, .3, d) * (1 - spot))
        rough = np.full(n, .55)
    elif kind == 'limb':
        u, N = info['u'], info['N']
        base = lookup(LIMB_COL[key[1] - key[1] % 2], U_BINS, NZ_BINS, u, N[:, 2])
        base = mix(base, PINK, smooth(.82, .97, u) * .7)
        # near legs take the photo directly; the far hind leg mirrors the near one; the far front leg
        # stands differently in the photo and keeps its own spots
        i = key[1]
        ii = i - i % 2
        src = {0: (1, None), 2: (3, None), 3: (-5, 3)}.get(i)
        if src:
            pc, pw = photo_layer(P, N, src[0], src[1], lookup(LIMB_RAW[ii], U_BINS, NZ_BINS, u, N[:, 2]),
                                 lookup(LIMB_CORR[ii], U_BINS, NZ_BINS, u, N[:, 2]))
        else:
            pc, pw = base, np.zeros(n)
        spot = spot_field(('limb', key[1]), P) * (1 - pw)
        col = mix(mix(base, SPOT_COL, spot), pc, pw)
        spot = np.maximum(spot, pw * smooth(.5, .2, pc.mean(-1)))
        h = tub_field('limb', P) * .02
        col = mix(col, np.clip(col * 1.1 + .02, 0, 1), smooth(.004, .016, h) * (1 - spot))
        rough = np.full(n, .55)
    elif kind == 'toe':
        u, N = info['u'], info['N']
        up = N[:, 2]
        base = mix(PINK, mix(PINK, srgb((232, 170, 70)), .5), smooth(.1, .6, up) * smooth(.45, .05, u))
        band = (.5 + .5 * np.cos(2 * np.pi * u * 3.2)) * smooth(.2, .6, up) * smooth(.85, .5, u)
        base = mix(base, srgb((205, 172, 150)), band * .3)
        col = mix(base, CLAW, smooth(.9, .96, u))
        h = .004 * np.cos(2 * np.pi * u * 4) * smooth(.85, .7, u)
        rough = np.where(u > .92, .35, .55)
    elif kind == 'lid':
        th = info['th']
        col = mix(srgb((236, 214, 140)), srgb((36, 30, 26)), smooth(-.1, -.6, np.cos(th)))
        h = np.zeros(n)
        rough = np.full(n, .5)
    return np.clip(col, 0, 1), h, rough


# ---------------------------------------------------------------- atlas
W = H = 2048
PAD = 6
rects = {'body': (0, 0, 2048, 1024)}
for i in range(4):
    rects[('limb', i)] = ((i % 2) * 1024, 1024 + (i // 2) * 256, 1024, 256)
for i in range(20):
    rects[('toe', i)] = ((i % 10) * 204, 1536 + (i // 10) * 112, 204, 112)
for i in range(2):
    rects[('lid', i)] = (i * 1024, 1760, 1024, 96)

part_list = [('body', None, 'body')] + [('limb', t, ('limb', i)) for i, t in enumerate(limbs)] + \
            [('toe', t, ('toe', i)) for i, t in enumerate(toes)] + [('lid', l, ('lid', i)) for i, l in enumerate(lids)]

albedo = np.zeros((H, W, 3)); albedo[:] = srgb((238, 230, 228))
normal = np.zeros((H, W, 3)); normal[:] = (.5, .5, 1)
rough_img = np.full((H, W), .55)


def to_uv(key, u, v):
    x0, y0, w, h = rects[key]
    return np.stack([(x0 + PAD + u * (w - 2 * PAD)) / W, (y0 + PAD + v * (h - 2 * PAD)) / H], -1)


print('baking textures…')
for kind, obj, key in part_list:
    x0, y0, w, h = rects[key]
    jj, ii = np.meshgrid(np.arange(h), np.arange(w), indexing='ij')
    u = np.clip((ii + .5 - PAD) / (w - 2 * PAD), 0, 1).ravel()
    v = ((jj + .5 - PAD) / (h - 2 * PAD)).ravel() % 1.0
    P, info = part_eval(kind, obj, u, v)
    col, hgt, rough = shade(kind, obj, P, info, key)
    albedo[y0:y0 + h, x0:x0 + w] = col.reshape(h, w, 3)
    rough_img[y0:y0 + h, x0:x0 + w] = rough.reshape(h, w)
    Hm = hgt.reshape(h, w)
    Pg = P.reshape(h, w, 3)
    dPc = np.linalg.norm(np.gradient(Pg, axis=1), axis=-1) + 1e-6
    dPr = np.linalg.norm(np.gradient(Pg, axis=0), axis=-1) + 1e-6
    # slopes in world units; where texels crowd together (poles) the ratio is meaningless, so it is capped
    gx = np.where(dPc > 2e-4, -np.gradient(Hm, axis=1) / dPc, 0)
    gy = np.where(dPr > 2e-4, np.gradient(Hm, axis=0) / dPr, 0)
    nrm = unit(np.stack([np.clip(gx, -1.2, 1.2), np.clip(gy, -1.2, 1.2), np.ones_like(Hm)], -1))
    normal[y0:y0 + h, x0:x0 + w] = nrm * .5 + .5

# eye: u = angle from the front (0..pi), v = around. Silver-grey iris with a dark net, slit pupil
EW = EH = 512
jj, ii = np.meshgrid(np.arange(EH), np.arange(EW), indexing='ij')
th = (jj + .5) / EH * np.pi
ph = 2 * np.pi * (ii + .5) / EW
x, y = np.sin(th) * np.cos(ph), np.sin(th) * np.sin(ph)
rr = np.where(th < np.pi / 2, np.sin(th), 1)
p3 = np.stack([x.ravel() * 6, y.ravel() * 6, np.zeros(x.size)], -1)
vein = fbm(p3, 4).reshape(x.shape)
vein2 = fbm(p3 * 2.2 + 9, 3).reshape(x.shape)
iris = mix(srgb((84, 86, 74)), srgb((124, 122, 104)), smooth(.25, .85, rr))
net = smooth(.06, .0, np.abs(vein - .5)) + .7 * smooth(.05, 0, np.abs(vein2 - .5))
iris = mix(iris, srgb((52, 46, 44)), np.clip(net, 0, 1) * .7)
iris = mix(iris, srgb((60, 54, 50)), smooth(.62, .9, rr))
pup = np.abs(x) / (.06 * np.sqrt(np.clip(1 - (y / .78) ** 2, 0, 1)) + 1e-6)
iris = mix(iris, srgb((24, 22, 20)), smooth(1.15, .9, pup) * (th < np.pi / 2) * .85)
eye_img = np.clip(iris, 0, 1)


# ---------------------------------------------------------------- meshes
def grid_mesh(kind, obj, nu, nv, key=None, ucurve=None, flip=False):
    uu = np.linspace(0, 1, nu + 1)
    if ucurve is not None:
        uu = ucurve(uu)
    vv = np.linspace(0, 1, nv + 1)
    U, V = np.meshgrid(uu, vv, indexing='ij')
    P, info = part_eval(kind, obj, U.ravel(), V.ravel())
    # normals by finite differences on the surface function (periodic in v)
    e = 1e-3
    Ui = np.clip(U.ravel(), 2e-4, 1 - 2e-4)
    Pa, _ = part_eval(kind, obj, np.clip(Ui + e, 0, 1), V.ravel())
    Pb, _ = part_eval(kind, obj, np.clip(Ui - e, 0, 1), V.ravel())
    Pc, _ = part_eval(kind, obj, Ui, V.ravel() + e)
    Pd, _ = part_eval(kind, obj, Ui, V.ravel() - e)
    N = unit(np.cross(Pa - Pb, Pc - Pd))
    if key is not None:
        UV = to_uv(key, U.ravel(), V.ravel())
    else:
        UV = np.stack([V.ravel(), U.ravel()], -1)
    idx = []
    for i in range(nu):
        for j in range(nv):
            a = i * (nv + 1) + j
            b = a + nv + 1
            idx += [a, b, a + 1, a + 1, b, b + 1]
    idx = np.array(idx, np.uint32).reshape(-1, 3)
    # outward winding from the signed volume of the closed surface; normals follow the faces
    c0 = P.mean(0)
    q0, q1, q2 = P[idx[:, 0]] - c0, P[idx[:, 1]] - c0, P[idx[:, 2]] - c0
    if np.sum(q0 * np.cross(q1, q2)) < 0:
        idx = idx[:, ::-1]
    fn = np.cross(P[idx[:, 1]] - P[idx[:, 0]], P[idx[:, 2]] - P[idx[:, 0]])
    if np.sum(fn * N[idx[:, 0]]) < 0:
        N = -N
    # area-weighted face normals, shared across the v seam and over each pole
    acc = np.zeros_like(P)
    for k in range(3):
        np.add.at(acc, idx[:, k], fn)
    A2 = acc.reshape(nu + 1, nv + 1, 3)
    A2[:, 0] += A2[:, nv]; A2[:, nv] = A2[:, 0]
    for r in (0, nu):
        if np.ptp(P.reshape(nu + 1, nv + 1, 3)[r], axis=0).max() < 1e-4:
            A2[r] = A2[r].sum(0)
    Nf = unit(A2.reshape(-1, 3))
    N = np.where((np.linalg.norm(A2.reshape(-1, 3), axis=1) > 1e-12)[:, None], Nf, N)
    return P, N, UV, idx


def bodycurve(t):
    # denser stations at snout and around the head
    s = t + .06 * np.sin(2 * np.pi * t) / (2 * np.pi) * 0
    return np.interp(t, [0, .1, .2, .55, 1], [0, .055, .14, .5, 1])


meshes = []
meshes.append(grid_mesh('body', None, 300, 80, 'body', ucurve=bodycurve))
for i, t in enumerate(limbs):
    meshes.append(grid_mesh('limb', t, 56, 28, ('limb', i)))
for i, t in enumerate(toes):
    meshes.append(grid_mesh('toe', t, 26, 12, ('toe', i)))
for i, l in enumerate(lids):
    meshes.append(grid_mesh('lid', l, 72, 14, ('lid', i)))
eye_meshes = [grid_mesh('eye', e, 40, 56) for e in eyes]


def merge(ms):
    Ps, Ns, UVs, Is, off = [], [], [], [], 0
    for P, N, UV, I in ms:
        Ps.append(P); Ns.append(N); UVs.append(UV); Is.append(I + off); off += len(P)
    return np.vstack(Ps), np.vstack(Ns), np.vstack(UVs), np.vstack(Is)


skin = merge(meshes)
eyem = merge(eye_meshes)


# ---------------------------------------------------------------- check against the photo
def raster(P, I, scale=4):
    x, y, _ = PF.project(P)
    im = Image.new('L', (PF.PW * scale, PF.PH * scale), 0)
    dr = ImageDraw.Draw(im)
    X, Y = x * scale, y * scale
    for t in I:
        dr.polygon([(X[t[0]], Y[t[0]]), (X[t[1]], Y[t[1]]), (X[t[2]], Y[t[2]])], fill=255)
    return np.asarray(im.resize((PF.PW, PF.PH), Image.BILINEAR)) > 127


model_mask = raster(skin[0], skin[3]) | raster(eyem[0], eyem[3])
ref = PF.MASK.copy()
crop = np.zeros_like(ref); crop[:, :PF.X_TB + 1] = True
crop[90:, 180:] = False          # the tail tip hangs over the rock's edge, which is not modelled
a, b = ref & crop, model_mask & crop
iou = (a & b).sum() / max(1, (a | b).sum())
vis = np.zeros(ref.shape + (3,), np.uint8) + 30
vis[a & b] = (235, 235, 235); vis[a & ~b] = (230, 40, 40); vis[~a & b] = (50, 90, 240)
vis[:, PF.X_TB + 1:] //= 3
Image.fromarray(vis).resize((PF.PW * 4, PF.PH * 4), Image.NEAREST).save(os.path.join(HERE, 'renders', 'fit_diff.png'))
print(f'silhouette vs photo (up to column {PF.X_TB}): IoU {iou:.3f}, photo only {int((a & ~b).sum())} px, '
      f'model only {int((~a & b).sum())} px')

# centre on the ground: lowest point at z=0, middle of the footprint at origin; glTF is Y-up
allP = np.vstack([skin[0], eyem[0]])
zmin = allP[:, 2].min()
cx, cy = (allP[:, 0].max() + allP[:, 0].min()) / 2, (allP[:, 1].max() + allP[:, 1].min()) / 2


def to_gltf(P, N):
    P = (P - [cx, cy, zmin]) / 100.0          # cm -> m
    P = np.stack([P[:, 0], P[:, 2], -P[:, 1]], -1)
    N = np.stack([N[:, 0], N[:, 2], -N[:, 1]], -1)
    return P.astype(np.float32), unit(N).astype(np.float32)


# ---------------------------------------------------------------- GLB writer
def img_bytes(arr, fmt, **kw):
    im = Image.fromarray((np.clip(arr, 0, 1) * 255 + .5).astype(np.uint8))
    b = io.BytesIO()
    im.save(b, fmt, **kw)
    return b.getvalue()


mr = np.zeros((H, W, 3))
mr[..., 1] = rough_img
images = [img_bytes(albedo, 'JPEG', quality=92, subsampling=0),
          img_bytes(normal, 'PNG', optimize=True),
          img_bytes(mr, 'JPEG', quality=90),
          img_bytes(eye_img, 'JPEG', quality=94, subsampling=0)]
mimes = ['image/jpeg', 'image/png', 'image/jpeg', 'image/jpeg']

blob = bytearray()
views, accessors = [], []


def add_view(data, target=None):
    while len(blob) % 4:
        blob.append(0)
    off = len(blob)
    blob.extend(data)
    v = {'buffer': 0, 'byteOffset': off, 'byteLength': len(data)}
    if target:
        v['target'] = target
    views.append(v)
    return len(views) - 1


def add_acc(arr, typ, comp, target, minmax=False):
    vi = add_view(arr.tobytes(), target)
    a = {'bufferView': vi, 'componentType': comp, 'count': len(arr), 'type': typ}
    if minmax:
        a['min'] = arr.min(0).tolist()
        a['max'] = arr.max(0).tolist()
    accessors.append(a)
    return len(accessors) - 1


prims = []
for (P, N, UV, I), mat in ((skin, 0), (eyem, 1)):
    Pg, Ng = to_gltf(P, N)
    ip = add_acc(Pg, 'VEC3', 5126, 34962, True)
    inn = add_acc(Ng, 'VEC3', 5126, 34962)
    iu = add_acc(UV.astype(np.float32), 'VEC2', 5126, 34962)
    ii = add_acc(I.astype(np.uint32).ravel(), 'SCALAR', 5125, 34963)
    prims.append({'attributes': {'POSITION': ip, 'NORMAL': inn, 'TEXCOORD_0': iu}, 'indices': ii, 'material': mat})

img_entries = []
for b, m in zip(images, mimes):
    img_entries.append({'bufferView': add_view(b), 'mimeType': m})

gltf = {
    'asset': {'version': '2.0', 'generator': 'build_gecko.py'},
    'scene': 0,
    'scenes': [{'nodes': [0]}],
    'nodes': [{'name': 'LeopardGecko', 'mesh': 0}],
    'meshes': [{'name': 'LeopardGecko', 'primitives': prims}],
    'materials': [
        {'name': 'Skin', 'pbrMetallicRoughness': {'baseColorTexture': {'index': 0}, 'metallicFactor': 0.0,
                                                  'roughnessFactor': 1.0, 'metallicRoughnessTexture': {'index': 2}},
         'normalTexture': {'index': 1, 'scale': 1.0}},
        {'name': 'Eye', 'pbrMetallicRoughness': {'baseColorTexture': {'index': 3}, 'metallicFactor': 0.0,
                                                 'roughnessFactor': 0.06}},
    ],
    'textures': [{'source': i, 'sampler': 0} for i in range(4)],
    'samplers': [{'magFilter': 9729, 'minFilter': 9987, 'wrapS': 33071, 'wrapT': 33071}],
    'images': img_entries,
    'accessors': accessors,
    'bufferViews': views,
}
while len(blob) % 4:
    blob.append(0)
gltf['buffers'] = [{'byteLength': len(blob)}]
js = json.dumps(gltf, separators=(',', ':')).encode()
js += b' ' * ((4 - len(js) % 4) % 4)
out = os.path.join(HERE, 'leopard_gecko.glb')
with open(out, 'wb') as f:
    f.write(struct.pack('<III', 0x46546C67, 2, 12 + 8 + len(js) + 8 + len(blob)))
    f.write(struct.pack('<II', len(js), 0x4E4F534A)); f.write(js)
    f.write(struct.pack('<II', len(blob), 0x004E4942)); f.write(blob)
nv = len(skin[0]) + len(eyem[0])
nt = len(skin[3]) + len(eyem[3])
print(f'wrote {out}: {os.path.getsize(out) / 1e6:.2f} MB, {nv} verts, {nt} tris')
PF.save_camera([cx, cy, zmin], os.path.join(HERE, 'renders', 'camera.json'))
Image.fromarray((albedo * 255).astype(np.uint8)).save(os.path.join(HERE, 'renders', 'albedo.jpg'), quality=85)
