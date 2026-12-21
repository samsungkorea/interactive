"""Leopard gecko (Eublepharis macularius): an anatomical, posable model that takes the reference
photo's pose.

The model is built once, symmetric, in its own standing pose, with a skeleton (spine, neck, head,
tail, the four legs and every toe). The reference photo (reference/side_photo.jpg, camera in
photo_fit.py) is matched by posing that skeleton only: joint rotations, never by bending the surface
itself. Body proportions follow the photo (photo_body.py fits the body's profile to it) and the
literature (head flat and broadest at the temples, snout obtusely pointed, short slender limbs, five
clawed toes without pads, movable eyelids, vertical pupil, fat segmented tail).

Units: cm. Model space: snout tip at X=0, body along -X, Z up, the photo's camera on the +Y side.
Output: leopard_gecko.glb (skinned mesh, rest pose standing; animation "photo" = the photo's pose)
"""
import io, json, math, os, struct, sys
import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage
from scipy.interpolate import PchipInterpolator

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import photo_fit as PF

rng = np.random.default_rng(11)


def smooth(a, b, x):
    t = np.clip((np.asarray(x, float) - a) / (b - a), 0, 1)
    return t * t * (3 - 2 * t)


def spow(x, p):
    return np.sign(x) * np.abs(x) ** p


def unit(v):
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-12)


def pchip(keys):
    k = np.array(keys, float)
    return PchipInterpolator(k[:, 0], k[:, 1], extrapolate=True)


def rot(axis, ang):
    axis = unit(np.asarray(axis, float))
    x, y, z = axis
    c, s = math.cos(ang), math.sin(ang)
    C = 1 - c
    return np.array([[c + x * x * C, x * y * C - z * s, x * z * C + y * s],
                     [y * x * C + z * s, c + y * y * C, y * z * C - x * s],
                     [z * x * C - y * s, z * y * C + x * s, c + z * z * C]])


def frame_from(t, up=(0, 0, 1)):
    """columns: t, lateral = up x t, up' = t x lateral"""
    t = unit(np.asarray(t, float))
    l = np.cross(up, t)
    if np.linalg.norm(l) < 1e-6:
        l = np.cross((1, 0, 0), t)
    l = unit(l)
    return np.stack([t, l, np.cross(t, l)], -1)


# ================================================================ the body as the photo shows it
F = np.load(os.path.join(HERE, 'reference', 'body_fit.npz'))
_u, _C = F['u'], F['C']
_s = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(_C, axis=0), axis=1))])   # arc length
LEN = float(_s[-1])
KB = float(F['KB'])


def _along(arr):
    return lambda s: np.interp(s, _s, arr)


_Bs = ndimage.gaussian_filter1d(F['B'], 28, mode='nearest')     # 0.005 cm steps: ~0.14 cm
# the tail past what the photo shows in profile: the fat, sausage-like tail of a well-fed leopard
# gecko, about as thick as its base for the first third, then tapering to a fine tip
_S_T0 = 13.6
_b0 = float(np.interp(_S_T0, _s, _Bs))
_TAILF = pchip([(0, 1), (.12, 1.03), (.3, .97), (.5, .8), (.7, .55), (.86, .32), (.95, .17), (1, .07)])
_Bs = np.where(_s > _S_T0, _b0 * _TAILF(np.clip((_s - _S_T0) / (_s[-1] - _S_T0), 0, 1)), _Bs)
SHAPE = {'tail': 1.0, 'arm': 1.0, 'leg': 1.0}
_fit_path = os.path.join(HERE, 'reference', 'shape_fit.json')
_FIT = json.load(open(_fit_path)) if os.path.exists(_fit_path) and not os.environ.get('FIT') else {}
SHAPE.update(_FIT.get('shape', {}))


def B(s):
    """half height (back) of the cross-section"""
    return np.interp(s, _s, _Bs) * (1 + (SHAPE['tail'] - 1) * smooth(_S_T0 - .6, _S_T0 + .6, s))
# half width, measured on the top-view reference photo (reference/top_photo.jpg) as a fraction of the
# snout-vent length: head broadest at the temples (0.21) over a clearly narrower neck (0.14), trunk
# widest behind its middle (0.245), narrow hips (0.18), the tail tapering from 0.17
WIDTH = pchip([(0, .10), (1.0, .15), (2.0, .19), (3.1, .212), (4.16, .19), (5.0, .142), (6.5, .172), (9.0, .232),
               (10.5, .245), (12.3, .178), (13.6, .168), (15.5, .155), (18, .125), (21, .085), (23.5, .045), (LEN, .02)])
SVL_CM = 12.6


def A(s):
    return WIDTH(np.asarray(s, float)) * SVL_CM / 2


EXP = _along(F['EXP'])      # superellipse exponent


# the traced tail line, corrected in the photo's image plane (pixels) at a few stations along it
TAIL_ST = [12.6, 15.0, 18.5, 22.5, 24.7]
TAILPOSE = {'off': [[0.0, 0.0] for _ in TAIL_ST]}
TAILPOSE.update({k: v for k, v in _FIT.get('tail', {}).items() if k == 'off'})


def photo_spine(s):
    s = np.asarray(s, float)
    C = np.stack([np.interp(s, _s, _C[:, k]) for k in range(3)], -1)
    off = np.array(TAILPOSE['off'], float)
    off[0] = 0
    dx = np.interp(s, TAIL_ST, off[:, 0]); dy = np.interp(s, TAIL_ST, off[:, 1])
    # x along -X, y down the camera's up direction (0, -sin E, -cos E)... in model terms
    d = np.stack([-dx * PF.K, -dy * PF.K * PF.SE, -dy * PF.K * PF.CE], -1)
    return C + d


def s_of_x(xpx):
    """arc length of the spine point under photo column xpx (head and trunk)"""
    X = -(xpx - PF.XS) * PF.K
    i = np.argmin(np.abs(_C[:2400, 0] - X))
    return float(_s[i])


# ---- landmarks along the body (arc length, cm)
S_HEAD = s_of_x(73)          # back of the skull, just behind the ear opening
S_SH = s_of_x(104)           # shoulder joint
S_HIP = s_of_x(170)          # hip joint
S_VENT = s_of_x(180)
print(f'body: {LEN:.1f} cm along the spine; head {S_HEAD:.2f}, shoulder {S_SH:.2f}, hip {S_HIP:.2f}, vent {S_VENT:.2f}')

# ================================================================ skeleton
class Skeleton:
    def __init__(self):
        self.names, self.parent, self.bind = [], [], []

    def add(self, name, parent, pos):
        self.names.append(name)
        self.parent.append(-1 if parent is None else self.names.index(parent))
        self.bind.append(np.asarray(pos, float))
        return len(self.names) - 1

    def idx(self, name):
        return self.names.index(name)


SK = Skeleton()
Z0 = 2.35                    # height of the spine above the ground when standing


def bind_axis(s):
    s = np.asarray(s, float)
    return np.stack([-s, np.zeros_like(s), np.full_like(s, Z0)], -1)


# axial joints: pelvis is the root; the trunk, neck and head run forward from it, the tail back
trunk_s = np.linspace(S_HIP + .1, S_SH - .35, 6)          # pivots, from the hips forward
neck_s = [S_SH - 1.05, S_HEAD + .55]
tail_n = 26
tail_s = S_HIP + .1 + np.cumsum(np.r_[S_VENT + .5 - (S_HIP + .1), np.full(tail_n - 1, (LEN - .4 - (S_VENT + .5)) / (tail_n - 1))])
tail_s = np.r_[S_HIP + .1, tail_s]
AX = []                      # (joint, s from, s to): the part of the spine each bone carries
prev = None
fw = list(trunk_s) + list(neck_s) + [S_HEAD]
for k, s0 in enumerate(fw):
    nm = 'pelvis' if k == 0 else (f'trunk{k}' if k < len(trunk_s) else (f'neck{k - len(trunk_s) + 1}' if s0 != S_HEAD else 'head'))
    j = SK.add(nm, prev, bind_axis(s0))
    s1 = fw[k + 1] if k + 1 < len(fw) else 0.0
    AX.append((j, s0, s1))
    prev = nm
par = 'pelvis'
for k in range(1, len(tail_s)):
    nm = f'tail{k}'
    j = SK.add(nm, par, bind_axis(tail_s[k]))
    s1 = tail_s[k + 1] if k + 1 < len(tail_s) else LEN
    AX.append((j, tail_s[k], s1))
    par = nm
# the pelvis bone carries the body from the hip pivot back to the first tail pivot too
AX.append((SK.idx('pelvis'), tail_s[0], tail_s[1]))
J_HEAD = SK.idx('head')


def axial_weights(s):
    """per vertex: up to two axial bones, blended smoothly across each pivot"""
    s = np.asarray(s, float)
    spans = sorted([(min(a, b), max(a, b), j) for j, a, b in AX])
    lo = np.array([a for a, _, _ in spans]); hi = np.array([b for _, b, _ in spans])
    jj = np.array([j for _, _, j in spans])
    k = np.clip(np.searchsorted(lo, s, side='right') - 1, 0, len(spans) - 1)
    J = np.stack([jj[k], jj[k]], -1)
    W = np.stack([np.ones_like(s), np.zeros_like(s)], -1)
    for i in range(len(spans) - 1):
        piv = hi[i]
        h = min(.42 * (hi[i] - lo[i]), .42 * (hi[i + 1] - lo[i + 1]), .55)
        if jj[i + 1] == J_HEAD or jj[i] == J_HEAD:
            h = min(h, .35)          # the skull is one rigid piece
        m = (s > piv - h) & (s < piv + h)
        t = smooth(piv - h, piv + h, s[m])
        J[m, 0], J[m, 1] = jj[i], jj[i + 1]
        W[m, 0], W[m, 1] = 1 - t, t
    return J, W


# ================================================================ pose: world rotation and pivot per joint
def axial_photo_pose():
    """rotations and pivots that lay the straight spine along the photo's spine line"""
    nJ = len(SK.names)
    R = np.tile(np.eye(3), (nJ, 1, 1)); T = np.array(SK.bind, float)
    Fb = frame_from((-1, 0, 0))
    for j, a, b in AX:
        sa, sb = (a, b) if a < b else (b, a)
        if j == SK.idx('pelvis'):
            sa, sb = trunk_s[1], trunk_s[0]          # the pelvis: the hips, its own span
        t = unit(photo_spine(sb) - photo_spine(sa))
        Fp = frame_from(t)
        R[j] = Fp @ Fb.T
        # the pivot on the bone's axis lands on the photo's spine line
        T[j] = photo_spine(SK.bind[j][0] * -1) + R[j] @ (SK.bind[j] - bind_axis(-SK.bind[j][0]))
    return R, T


R_ph, T_ph = axial_photo_pose()


def skin_points(P, J, W, R, T):
    """linear blend skinning: P (bind) -> posed"""
    out = np.zeros_like(P)
    for k in range(J.shape[1]):
        j = J[:, k]
        q = np.einsum('nij,nj->ni', R[j], P - np.array(SK.bind)[j]) + T[j]
        out += W[:, k:k + 1] * q
    return out


def skin_normals(N, J, W, R):
    out = np.zeros_like(N)
    for k in range(J.shape[1]):
        out += W[:, k:k + 1] * np.einsum('nij,nj->ni', R[J[:, k]], N)
    return unit(out)


# ================================================================ the axial body in the standing pose
# The head is one rigid bone: what the photo's spine line does inside it (the snout dips) becomes
# the head's own shape, measured from the bone's axis.
def head_offset(s):
    """photo spine relative to the head bone's straight axis, in that bone's frame"""
    s = np.asarray(s, float)
    j = J_HEAD
    q = photo_spine(s) - T_ph[j]
    loc = np.einsum('ij,nj->ni', R_ph[j].T, q.reshape(-1, 3)).reshape(q.shape)   # back in the bind frame
    pb = SK.bind[j] + loc
    w = smooth(S_HEAD + .3, S_HEAD - .2, s)[..., None]
    return (pb - bind_axis(s)) * w


def endround(s):
    g0 = np.sqrt(np.clip(1 - (1 - np.clip(s / .42, 0, 1)) ** 2, 0, 1))
    g1 = np.sqrt(np.clip(1 - (1 - np.clip((LEN - s) / .3, 0, 1)) ** 2, 0, 1))
    return g0 * g1


def body_section(s, v):
    th = -np.pi / 2 + 2 * np.pi * v
    n = EXP(s)
    g = endround(s)
    a, b = A(s) * g, B(s) * g
    c, sn = np.cos(th), np.sin(th)
    # the head: a flat crown with rounded edges, the lower jaw narrowing to the throat
    hd = smooth(S_HEAD + .6, S_HEAD - .4, s) * smooth(.1, .8, s)
    nu_ = n + 1.0 * hd
    nl_ = n - .3 * hd
    nn = np.where(sn >= 0, nu_, nl_)
    yl = a * spow(c, 2 / nn) * np.where(sn < 0, 1 - .12 * hd * np.abs(sn), 1.0)
    zl = b * np.where(sn < 0, KB, 1.0) * spow(sn, 2 / nn)
    return yl, zl, c, sn


def body_bind_raw(s, v):
    yl, zl, c, sn = body_section(s, v)
    C = bind_axis(s) + head_offset(s)
    P = C + np.stack([np.zeros_like(yl), -yl, zl], -1)
    return P, c, sn


print('pose check: head bone pitch in the photo %.1f deg, pelvis %.1f deg' % (
    math.degrees(math.asin(np.clip(R_ph[J_HEAD][2, 0], -1, 1))) * -1, math.degrees(math.asin(np.clip(R_ph[0][2, 0], -1, 1))) * -1))


def raster(P, I, scale=4):
    x, y, _ = PF.project(P)
    im = Image.new('L', (PF.PW * scale, PF.PH * scale), 0)
    dr = ImageDraw.Draw(im)
    X, Y = x * scale, y * scale
    for t in I:
        dr.polygon([(X[t[0]], Y[t[0]]), (X[t[1]], Y[t[1]]), (X[t[2]], Y[t[2]])], fill=255)
    return np.asarray(im) > 127


def grid_idx(nu, nv):
    i, j = np.meshgrid(np.arange(nu), np.arange(nv), indexing='ij')
    a = (i * (nv + 1) + j).ravel(); b = a + nv + 1
    return np.stack([np.stack([a, b, a + 1], -1), np.stack([a + 1, b, b + 1], -1)], 1).reshape(-1, 3)


# ================================================================ legs and toes
def catmull(pts, n=300):
    pts = np.asarray(pts, float)
    P = np.vstack([2 * pts[0] - pts[1], pts, 2 * pts[-1] - pts[-2]])
    out = []
    for i in range(1, len(P) - 2):
        p0, p1, p2, p3 = P[i - 1], P[i], P[i + 1], P[i + 2]
        t = np.linspace(0, 1, n, endpoint=False)[:, None]
        out.append(.5 * ((2 * p1) + (-p0 + p2) * t + (2 * p0 - 5 * p1 + 4 * p2 - p3) * t * t + (-p0 + 3 * p1 - 3 * p2 + p3) * t ** 3))
    out.append(P[-2][None])
    return np.vstack(out), n


class Tube:
    """a swept round section along a smooth curve through pts (rotation-minimising frame)"""

    def __init__(self, pts, rad, flat=None, up=(0, 0, 1), cap0=.15, cap1=.1):
        C, n = catmull(pts)
        L = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(C, axis=0), axis=1))])
        self.length, self.t, self.C = L[-1], L / L[-1], C
        self.knots = self.t[np.arange(len(pts)) * n]          # curve parameter at each given point
        T = unit(np.gradient(C, axis=0))
        Nn = np.zeros_like(C)
        n0 = np.asarray(up, float)
        Nn[0] = unit(n0 - T[0] * np.dot(n0, T[0]))
        for i in range(1, len(C)):
            v1 = C[i] - C[i - 1]
            c1 = v1 @ v1
            if c1 < 1e-16:
                Nn[i] = Nn[i - 1]; continue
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

    def eval(self, u, v):
        u = np.clip(u, 0, 1)
        idx = lambda arr: np.stack([np.interp(u, self.t, arr[:, k]) for k in range(3)], -1)
        C, N, Bn = idx(self.C), unit(idx(self.N)), unit(idx(self.Bn))
        L = self.length
        g = np.sqrt(np.clip(1 - (1 - np.clip(u * L / self.cap0, 0, 1)) ** 2, 0, 1)) * \
            np.sqrt(np.clip(1 - (1 - np.clip((1 - u) * L / self.cap1, 0, 1)) ** 2, 0, 1))
        r = self.rad(u) * g
        th = 2 * np.pi * v
        f = self.flat(u)
        return C + (r * np.cos(th))[:, None] * Bn / np.sqrt(f)[:, None] + (r * np.sin(th) * np.sqrt(f))[:, None] * N


# anatomy (cm): short, slender limbs; the hind leg about a third of the snout-vent length
LIMB = {
    'arm': dict(s=S_SH, L=(1.45, 1.55, .50), out=.62, down=.30, upper=(-.55, .75, -.38), heading=(.8, .35),
                hand=(.5, .38, -.3), palm_r=.25, toe_L=(.40, .60, .74, .77, .58), toe_ang=(-8, 22, 52, 84, 120),
                rad=[(0, .66), (.18, .58), (.36, .47), (.5, .40), (.62, .36), (.80, .30), (.9, .25), (1, .21)]),
    'leg': dict(s=S_HIP, L=(1.85, 1.70, .70), out=.62, down=.30, upper=(.35, .9, -.2), heading=(-.75, .4),
                hand=(-.05, .6, -.3), palm_r=.4, toe_L=(.40, .62, .82, .98, .62), toe_ang=(12, 38, 64, 92, 138),
                rad=[(0, .82), (.18, .72), (.36, .58), (.5, .45), (.62, .40), (.80, .32), (.9, .26), (1, .22)]),
}
PALM_Z = .12                 # sole centre above the ground


def limb_bind(kind, side):
    """standing pose of one leg: joint points (shoulder/hip, elbow/knee, wrist/ankle, sole centre),
    the sole's frame, and each toe's base and tip. side +1 is the camera side (+Y)."""
    d = LIMB[kind]
    s = d['s']
    S = np.array([-s, side * d['out'] * A(s), Z0 - d['down'] * B(s)])
    Lu, Ll, Lm = d['L']
    up = unit(np.array(d['upper']) * [1, side, 1])
    E = S + Lu * up
    hv = unit(np.array(d['hand']) * [1, side, 1])
    Wz = PALM_Z - Lm * hv[2]
    dz = Wz - E[2]
    hor = math.sqrt(max(Ll ** 2 - dz ** 2, 1e-6))
    hd = unit(np.array([d['heading'][0], side * d['heading'][1], 0]))
    W = E + hd * hor + np.array([0, 0, dz])
    P = W + Lm * hv
    fwd = unit(hv * [1, 1, 0])
    lat = np.cross([0, 0, 1], fwd)
    toes = []
    for L, ang in zip(d['toe_L'], d['toe_ang']):
        a = math.radians(ang) * side
        dirn = unit(np.array([math.cos(a), math.sin(a), 0]))
        base = P + d['palm_r'] * dirn + [0, 0, -.02]
        tip = base + L * unit(dirn + [0, 0, -.12])
        toes.append((base, tip))
    return [S, E, W, P], toes


LEGS = []                    # one entry per leg: kind, side, bones, bind joints, toes
for kind, parent in (('arm', None), ('leg', 'pelvis')):
    for side in (+1, -1):
        sname = 'R' if side > 0 else 'L'
        jp, toes = limb_bind(kind, side)
        par_nm = parent or [SK.names[j] for j, a, b in AX if min(a, b) <= LIMB[kind]['s'] <= max(a, b)][0]
        names = [f'{sname}_{kind}_{p}' for p in ('upper', 'lower', 'hand')]
        SK.add(names[0], par_nm, jp[0]); SK.add(names[1], names[0], jp[1]); SK.add(names[2], names[1], jp[2])
        tn = []
        for k, (b0, t0) in enumerate(toes):
            nm = f'{sname}_{kind}_d{k + 1}'
            SK.add(nm, names[2], b0)
            tn.append(nm)
        LEGS.append(dict(kind=kind, side=side, parent=par_nm, bones=names, toe_bones=tn, J=jp, toes=toes))


R_ph, T_ph = axial_photo_pose()      # again, now with every joint


def limb_weights(knots, length, jb, u):
    """parent (inside the body), upper, lower, hand: blended across the shoulder/hip, elbow/knee, wrist/ankle"""
    J = np.zeros((len(u), 2), int); Wt = np.zeros((len(u), 2))
    seg = np.clip(np.searchsorted(knots[1:4], u), 0, 3)
    J[:, 0] = np.array(jb)[seg]; Wt[:, 0] = 1
    for i, h in ((1, .22), (2, .2), (3, .12)):
        piv = knots[i]; hh = h / length
        m = (u > piv - hh) & (u < piv + hh)
        t = smooth(piv - hh, piv + hh, u[m])
        J[m, 0], J[m, 1] = jb[i - 1], jb[i]
        Wt[m, 0], Wt[m, 1] = 1 - t, t
    return J, Wt


def limb_surfaces(leg):
    """the leg and its toes in the standing pose: surface functions over (u, v) and skin weights"""
    S, E, W, P = leg['J']
    d = LIMB[leg['kind']]
    side = leg['side']
    S_in = S + np.array([0, -side * .4, .12])                   # the leg root sits inside the flank
    tube = Tube([S_in, S, E, W, P + unit(P - W) * .05], [(a, r * SHAPE[leg['kind']]) for a, r in d['rad']],
                flat=[(0, 1), (.6, 1.05), (.85, 1.3), (1, 2.1)], cap0=.3, cap1=.12)
    jb = [SK.idx(leg['parent'])] + [SK.idx(b) for b in leg['bones']]
    out = [dict(key=('limb', leg['kind'], side), nu=64, nv=28,
                f=lambda u, v, t=tube: (t.eval(u, v), dict(u=u, v=v)),
                w=lambda u, v, info, t=tube, jb=jb: limb_weights(t.knots, t.length, jb, u))]
    for i, (b0, t0) in enumerate(leg['toes']):
        dvec = t0 - b0
        ud = unit(dvec)
        claw = t0 + ud * .09 + np.array([0, 0, -.045])
        pts = [b0 - ud * .06 + [0, 0, .03], b0 + dvec * .35 + [0, 0, .04], b0 + dvec * .7 + [0, 0, .025], t0, claw]
        sc = .92 if i in (0, 4) else 1.0
        r0 = .14 if leg['kind'] == 'leg' else .125
        rad = [(0, r0 * sc), (.2, .8 * r0 * sc), (.4, .72 * r0 * sc), (.55, .74 * r0 * sc), (.7, .66 * r0 * sc),
               (.8, .6 * r0 * sc), (.86, .42 * r0), (.93, .26 * r0), (1, .08 * r0)]
        tt = Tube(pts, rad, flat=[(0, .55), (.6, .62), (.82, .7), (.9, .9), (1, 1.0)], cap0=.04, cap1=.01)
        jh, jd = SK.idx(leg['bones'][2]), SK.idx(leg['toe_bones'][i])

        def tw(u, v, info, jh=jh, jd=jd):
            t = smooth(.0, .28, u)
            return np.stack([np.full(len(u), jh), np.full(len(u), jd)], -1), np.stack([1 - t, t], -1)
        out.append(dict(key=('toe', leg['kind'], side, i), nu=30, nv=12,
                        f=lambda u, v, t=tt: (t.eval(u, v), dict(u=u, v=v, claw_u=t.knots[3])), w=tw))
    return out


# ================================================================ the photo's pose of the legs
def on_ray(x, y):
    """photo pixel -> the camera ray through it: point at Y=0 and direction per unit Y"""
    return PF.unproject(x, y, 0.0), np.array([0, 1, PF.SE / PF.CE])


def reach(prev, px, L, side):
    """the point seen at photo pixel px at distance L from prev; of the two, the one further to
    `side` (+1 toward the camera). Without one (the bone is shorter than it looks) the nearest point
    on the ray, pulled in to length L."""
    q0, dq = on_ray(*px)
    w = q0 - prev
    a, b, c = dq @ dq, 2 * dq @ w, w @ w - L * L
    disc = b * b - 4 * a * c
    if disc >= 0:
        r = np.array([(-b + math.sqrt(disc)) / (2 * a), (-b - math.sqrt(disc)) / (2 * a)])
        Y = r.max() if side > 0 else r.min()
        return q0 + Y * dq, 0.0
    Y = -b / (2 * a)
    Q = q0 + Y * dq
    return prev + L * unit(Q - prev), float(np.linalg.norm(Q - prev) - L)


def align(db, nb, dp, np_):
    """rotation taking direction db (with reference normal nb) onto dp (with np_)"""
    def fr(d, n):
        d = unit(d); n = unit(n - d * (n @ d))
        return np.stack([d, n, np.cross(d, n)], -1)
    return fr(dp, np_) @ fr(db, nb).T


# leg landmarks in the photo (pixels): shoulder/hip, elbow/knee, wrist/ankle, sole centre, toe tips
PHOTO_LEGS = {
    ('arm', +1): dict(px=[(103, 64), (91, 85), (89, 89)],
                      toes=[(78, 89), (83, 94), (88.5, 96.5), (96, 96), (100, 92.5)]),
    ('leg', +1): dict(px=[(170, 72), (170, 88), (168, 92)],
                      toes=[(149, 88.5), (153, 94), (167, 98.5), (179, 95.5), (184.5, 92)]),
    ('arm', -1): dict(px=[(86, 62), (78, 77), (74, 80)],
                      toes=[(61.5, 79.5), (63, 74.5), (68.5, 80.5), (74, 80), (77.5, 80.5)]),
}


def world_of(R, T, j, p_bind):
    return R[j] @ (np.asarray(p_bind) - SK.bind[j]) + T[j]


def pose_leg(leg, R, T, target=None):
    """photo pose of one leg from its landmarks: two-bone reach by length, the sole flat on its
    ground, each toe swung (and its length kept within anatomy) onto its tip pixel"""
    S, E, W, P = leg['J']
    jp = SK.idx(leg['parent'])
    jb = [SK.idx(b) for b in leg['bones']]
    Lu, Ll, Lm = (np.linalg.norm(E - S), np.linalg.norm(W - E), np.linalg.norm(P - W))
    side = leg['side']
    S_w = world_of(R, T, jp, S)
    lm = PHOTO_LEGS[(leg['kind'], side)]
    E_w, e1 = reach(S_w, lm['px'][0], Lu, side)
    W_w, e2 = reach(E_w, lm['px'][1], Ll, side)
    # the sole centre and the foot's turn are fitted so the toes come out in anatomical proportion
    best = None
    pat = TOE_PATTERN[leg['kind']]
    for dx in range(-5, 6):
        for dy in range(-4, 5):
            Pc, e3c = reach(W_w, (lm['px'][2][0] + dx, lm['px'][2][1] + dy), Lm, side)
            for yaw in np.radians(np.arange(-50, 51, 10)):
                Rh = rot((0, 0, 1), yaw) @ align(P - W, np.array([0, 0, 1.0]), Pc - W_w, np.array([0, 0, 1.0]))
                need = []
                for (b0, t0), (tx, ty) in zip(leg['toes'], sorted(lm['toes'], key=lambda p: p[0])):
                    bw = Rh @ (b0 - W) + W_w
                    q0, dq = on_ray(tx, ty)
                    w = bw - q0
                    need.append(np.linalg.norm(w - dq * (w @ dq) / (dq @ dq)))
                r = np.log(np.maximum(need, .05) / pat)
                c = np.std(r) + .6 * np.mean(r) + .004 * (dx * dx + dy * dy) + .05 * yaw * yaw
                if best is None or c < best[0]:
                    best = (c, Pc, e3c, Rh)
    _, P_w, e3, Rh_best = best
    # bones: the leg's bend plane carries the twist of upper and lower bones
    nb = np.cross(E - S, W - E); npp = np.cross(E_w - S_w, W_w - E_w)
    R[jb[0]] = align(E - S, nb, E_w - S_w, npp); T[jb[0]] = S_w
    R[jb[1]] = align(W - E, nb, W_w - E_w, npp); T[jb[1]] = E_w
    # the hand/foot: sole normal stays up
    R[jb[2]] = Rh_best; T[jb[2]] = W_w
    ground = P_w[2] - PALM_Z
    errs = [e1, e2, e3]
    assign_toes(leg, R, T)
    lm = PHOTO_LEGS[(leg['kind'], side)]
    leg['toe_seen'] = []
    for k, (b0, t0) in enumerate(leg['toes']):
        b_w = world_of(R, T, jb[2], b0)
        tx, ty = lm['toes'][k]
        q0, dq = on_ray(tx, ty)
        # on the tip's camera ray, the point nearest the ground under the toe
        Yg = (ground + .03 - q0[2]) / dq[2]
        leg['toe_seen'].append((b_w, q0 + Yg * dq, (tx, ty)))
    return errs


def pose_toes(leg, R, T):
    """each toe swung onto its tip pixel, at its (symmetric, fixed) length, the depth chosen
    nearest the ground"""
    jh = SK.idx(leg['bones'][2])
    out = []
    for k, (b0, t0) in enumerate(leg['toes']):
        j = SK.idx(leg['toe_bones'][k])
        b_w = world_of(R, T, jh, b0)
        L0 = np.linalg.norm(t0 - b0)
        _, g, px = leg['toe_seen'][k]
        q0, dq = on_ray(*px)
        w = q0 - b_w
        a, bq, c = dq @ dq, 2 * dq @ w, w @ w - L0 * L0
        disc = bq * bq - 4 * a * c
        if disc >= 0:
            r = np.array([(-bq + math.sqrt(disc)) / (2 * a), (-bq - math.sqrt(disc)) / (2 * a)])
            Yg = (g - q0) @ dq / (dq @ dq)
            tip = q0 + r[np.argmin(np.abs(r - Yg))] * dq
            short = 0.0
        else:
            Q = q0 + (-bq / (2 * a)) * dq
            tip = b_w + L0 * unit(Q - b_w)
            short = float(np.linalg.norm(Q - b_w) - L0)
        R[j] = align(t0 - b0, np.array([0, 0, 1.0]), tip - b_w, np.array([0, 0, 1.0])); T[j] = b_w
        out.append(short)
    return out


TOE_PATTERN = {'arm': np.array([.55, .80, .95, 1.0, .85]), 'leg': np.array([.45, .70, .88, 1.0, .80])}


def assign_toes(leg, R, T):
    """which photo tip belongs to which toe: the first toe points furthest forward, the fifth
    furthest back (forward is to the left in the photo)"""
    lm = PHOTO_LEGS[(leg['kind'], leg['side'])]
    lm['toes'] = sorted(lm['toes'], key=lambda p: p[0])


def set_toe_lengths(legs):
    """toe lengths: the anatomical pattern, scaled so that each toe is at least as long as it looks
    in the photo; the same left and right"""
    for kind in ('arm', 'leg'):
        pat = TOE_PATTERN[kind]
        need = np.zeros(5)
        for l in legs:
            if l['kind'] == kind and 'toe_seen' in l:
                for k, (b_w, g, px) in enumerate(l['toe_seen']):
                    q0, dq = on_ray(*px)
                    w = b_w - q0
                    need[k] = max(need[k], np.linalg.norm(w - dq * (w @ dq) / (dq @ dq)) * 1.05)
        sc = min(np.percentile(need / pat, 70), 1.05 if kind == 'arm' else 1.3)
        Ls = np.clip(np.maximum(pat * sc, need), pat * sc * .9, pat * sc * 1.25)
        for l in legs:
            if l['kind'] == kind:
                l['toes'] = [(b0, b0 + Lk * unit(t0 - b0)) for (b0, t0), Lk in zip(l['toes'], Ls)]
        LIMB[kind]['toe_L_fit'] = Ls
        LIMB[kind]['toe_need'] = need


def mirror_leg_pose(src, dst, R, T):
    """the far hind leg: the near one's pose mirrored through the pelvis"""
    jp = SK.idx(src['parent'])
    M = np.diag([1, -1, 1.0])
    Rp, Tp = R[jp], T[jp]
    for a, b in zip(src['bones'] + src['toe_bones'], dst['bones'] + dst['toe_bones']):
        ja, jb_ = SK.idx(a), SK.idx(b)
        Rl = Rp.T @ R[ja]                                  # in the pelvis frame
        tl = Rp.T @ (T[ja] - Tp)
        R[jb_] = Rp @ (M @ Rl @ M)
        T[jb_] = Rp @ (M @ tl) + Tp


# ================================================================ the photo pose of everything
def photo_pose():
    R, T = axial_photo_pose()
    for l in LEGS:
        if (l['kind'], l['side']) in PHOTO_LEGS:
            pose_leg(l, R, T)
    set_toe_lengths(LEGS)
    for l in LEGS:
        if (l['kind'], l['side']) in PHOTO_LEGS:
            pose_toes(l, R, T)
    near_leg = [l for l in LEGS if l['kind'] == 'leg' and l['side'] > 0][0]
    far_leg = [l for l in LEGS if l['kind'] == 'leg' and l['side'] < 0][0]
    mirror_leg_pose(near_leg, far_leg, R, T)
    return R, T


for _k, _off in _FIT.get('landmarks', {}).items():
    kind, side, i = _k.split(':')
    pl = PHOTO_LEGS[(kind, int(side))]['px']
    x, y = pl[int(i)]
    pl[int(i)] = (x + _off[0], y + _off[1])
R_ph, T_ph = photo_pose()
for l in LEGS:
    for k, (b0, t0) in enumerate(l['toes']):
        SK.bind[SK.idx(l['toe_bones'][k])] = b0


# ================================================================ head: eyes, lids, ear, mouth, nostrils
def posed_body(s, v):
    P, c, sn = body_bind_raw(s, v)
    J, W = axial_weights(s)
    return skin_points(P, J, W, R_ph, T_ph), c, sn


def near_theta(s, y_px):
    """section angle on the camera side whose photo-pose point lands on photo row y_px"""
    th = np.linspace(np.pi * .5, np.pi * 1.5, 721)
    v = (th + np.pi / 2) / (2 * np.pi)
    P, c, sn = posed_body(np.full(len(v), s), v)
    _, y, d = PF.project(P)
    return th[np.argmin(np.abs(y - y_px) - 1e-3 * d)]


def px_to_s(x):
    return s_of_x(x)


EYE_PX = (52.0, 29.0)
EYE_R = .44
EYE_S = px_to_s(EYE_PX[0])
EYE_SIN = math.sin(near_theta(EYE_S, EYE_PX[1] + 1.0))
_lip_px = [(29.5, 35.5), (34, 37.5), (42, 39.2), (50, 40.4), (58, 41.8), (64, 43.0), (68, 43.2)]
LIP = pchip([(px_to_s(x), math.sin(near_theta(px_to_s(x), y))) for x, y in _lip_px])
LIP_END = px_to_s(68)
EAR_S, EAR_SIN = px_to_s(76.5), math.sin(near_theta(px_to_s(76.5), 38.5))
NOS_S, NOS_SIN = .22, .45
print(f'  eye at s={EYE_S:.2f} (sin {EYE_SIN:.2f}), mouth corner s={LIP_END:.2f}, ear s={EAR_S:.2f}')


def lip(s):
    return LIP(np.clip(s, px_to_s(29.5), LIP_END))


def body_disp(s, c, sn):
    """small reliefs (cm, outward): lip groove, eye mounds, brow, ear pits, nostrils"""
    d = np.zeros_like(s)
    side = np.abs(c)
    L = lip(s)
    on = smooth(.04, .25, s) * smooth(LIP_END + .12, LIP_END - .1, s)
    d -= .018 * on * np.exp(-((sn - L) / .03) ** 2) * (side > .15)
    d += .05 * np.exp(-((s - EYE_S) / .45) ** 2 - ((sn - EYE_SIN) / .3) ** 2) * smooth(.2, .5, side)
    d -= .06 * np.exp(-((s - EAR_S) / .1) ** 2 - ((sn - EAR_SIN) / .1) ** 2) * smooth(.5, .8, side)
    d -= .03 * np.exp(-((s - NOS_S) / .05) ** 2 - ((sn - NOS_SIN) / .1) ** 2) * smooth(.2, .45, side)
    # the tail's fat segments: shallow grooves between rings about 0.42 cm apart
    tl = smooth(S_VENT + .3, S_VENT + 1.0, s) * smooth(LEN - .5, LEN - 2.5, s)
    d -= .035 * tl * (B(s) / 1.6) * smooth(.55, 1.0, np.cos(np.pi * (s - S_VENT) / .42) ** 2)
    # shoulders and hips swell a little where the legs attach
    for s0, l in ((S_SH, 'arm'), (S_HIP, 'leg')):
        d += .08 * np.exp(-((s - s0) / .7) ** 2 - ((sn + .25) / .45) ** 2) * smooth(.4, .8, side)
    return d


def body_point(s, v):
    P, c, sn = body_bind_raw(s, v)
    e = 1e-2
    Pa, _, _ = body_bind_raw(np.clip(s + e, 1e-3, LEN - 1e-3), v)
    Pb, _, _ = body_bind_raw(np.clip(s - e, 1e-3, LEN - 1e-3), v)
    Pc, _, _ = body_bind_raw(s, v + e)
    Pd, _, _ = body_bind_raw(s, v - e)
    N = unit(np.cross(Pa - Pb, Pc - Pd))
    ax = bind_axis(s) + head_offset(s)
    N = N * np.sign(np.sum(N * (P - ax), -1) + 1e-12)[:, None]
    return P + body_disp(s, c, sn)[:, None] * N, c, sn, N


class Eye:
    """eyeball in its socket; side +1 camera side. Gecko eyes look out sideways and a little forward"""

    def __init__(self, side):
        th = math.pi - math.asin(EYE_SIN) if side > 0 else math.asin(EYE_SIN)
        v = np.array([(th + np.pi / 2) / (2 * np.pi)])
        P, c, sn, N = body_point(np.array([EYE_S]), v)
        ax = unit(N[0] + np.array([.25, 0, .05]))
        self.alpha = math.radians(62)
        self.c = P[0] - ax * EYE_R * math.cos(self.alpha) - ax * .03
        self.ax = ax
        self.up = unit(np.array([0, 0, 1.0]) - ax * ax[2])
        self.rt = np.cross(self.up, ax)
        self.side = side

    def eval(self, u, v):
        th = np.clip(u, 0, 1) * np.pi
        ph = 2 * np.pi * v
        x, y, z = np.sin(th) * np.cos(ph), np.sin(th) * np.sin(ph), np.cos(th)
        d = x[:, None] * self.rt + y[:, None] * self.up + z[:, None] * self.ax
        return self.c + EYE_R * d, dict(x=x, y=y, z=z)


class Lid:
    """the movable eyelid: a soft ring round the eye, thicker above and below"""

    def __init__(self, eye):
        self.e = eye

    def eval(self, u, v):
        e = self.e
        a = e.alpha - math.radians(3)
        ph = 2 * np.pi * u
        ring = np.cos(ph)[:, None] * e.rt + np.sin(ph)[:, None] * e.up
        cl = e.c + EYE_R * 1.02 * (math.sin(a) * ring + math.cos(a) * e.ax)
        rn = unit(math.sin(a) * ring + math.cos(a) * e.ax)
        tg = unit(math.cos(a) * ring - math.sin(a) * e.ax)
        th = 2 * np.pi * v
        r = .07 + .02 * np.abs(np.sin(ph))[:, None][:, 0]
        P = cl + r[:, None] * (np.cos(th)[:, None] * tg * 1.2 + np.sin(th)[:, None] * rn)
        return P, dict(th=th)


EYES = [Eye(+1), Eye(-1)]
LIDS = [Lid(e) for e in EYES]


# ================================================================ mesh parts
def grid_part(key, Pfun, nu, nv, J, W, info=None, us=None):
    """a (nu+1) x (nv+1) grid surface; normals from its faces, shared over seam and poles"""
    P = Pfun
    I = grid_idx(nu, nv)
    c0 = P.mean(0)
    q0, q1, q2 = P[I[:, 0]] - c0, P[I[:, 1]] - c0, P[I[:, 2]] - c0
    if np.sum(q0 * np.cross(q1, q2)) < 0:
        I = I[:, ::-1]
    fn = np.cross(P[I[:, 1]] - P[I[:, 0]], P[I[:, 2]] - P[I[:, 0]])
    acc = np.zeros_like(P)
    for k in range(3):
        np.add.at(acc, I[:, k], fn)
    A2 = acc.reshape(nu + 1, nv + 1, 3)
    A2[:, 0] += A2[:, nv]; A2[:, nv] = A2[:, 0]
    for r in (0, nu):
        if np.ptp(P.reshape(nu + 1, nv + 1, 3)[r], axis=0).max() < 1e-3:
            A2[r] = A2[r].sum(0)
    N = unit(A2.reshape(-1, 3))
    return dict(key=key, P=P, N=N, I=I, J=J, W=W, nu=nu, nv=nv, info=info or {})


def body_ucurve(t):
    return np.interp(t, [0, .06, .16, .55, 1], [0, .05, .15, .52, 1])


def head_w(u, v, info):
    n = len(u)
    return np.full((n, 2), SK.idx('head')), np.c_[np.ones(n), np.zeros(n)]


def body_f(u, v):
    s = body_ucurve(u) * LEN
    P, c, sn, _ = body_point(s, v)
    return P, dict(s=s, v=v, c=c, sn=sn)


def surfaces():
    """every part of the gecko: key, mesh resolution, surface function f(u, v) and skin weights w"""
    out = [dict(key='body', nu=300, nv=80, f=body_f, w=lambda u, v, info: axial_weights(info['s']))]
    for leg in LEGS:
        out += limb_surfaces(leg)
    for e, l in zip(EYES, LIDS):
        out.append(dict(key=('eye', e.side), nu=40, nv=48, f=e.eval, w=head_w))
        out.append(dict(key=('lid', e.side), nu=72, nv=12, f=lambda u, v, l=l: (l.eval(u, v)[0], dict(u=u, v=v)), w=head_w))
    return out


def build_parts():
    parts = []
    for sf in surfaces():
        nu, nv = sf['nu'], sf['nv']
        U, V = np.meshgrid(np.linspace(0, 1, nu + 1), np.linspace(0, 1, nv + 1), indexing='ij')
        P, info = sf['f'](U.ravel(), V.ravel())
        J, W = sf['w'](U.ravel(), V.ravel(), info)
        parts.append(grid_part(sf['key'], P, nu, nv, J, W, info))
    return parts


# ================================================================ the standing pose
def fk(local):
    """world rotations/pivots from local rotations about each joint (bind rotations are identity)"""
    nJ = len(SK.names)
    R = np.zeros((nJ, 3, 3)); T = np.zeros((nJ, 3))
    for j in range(nJ):          # parents come first
        p = SK.parent[j]
        L = local.get(SK.names[j], np.eye(3))
        if p < 0:
            R[j] = L; T[j] = SK.bind[j]
        else:
            R[j] = R[p] @ L
            T[j] = T[p] + R[p] @ (SK.bind[j] - SK.bind[p])
    return R, T


def natural_pose():
    """standing at rest: the head raised a little, the tail sloping to the ground and lying on it
    in a gentle curve"""
    loc = {'neck1': rot((0, 1, 0), math.radians(-7)), 'neck2': rot((0, 1, 0), math.radians(-6)),
           'head': rot((0, 1, 0), math.radians(-3))}
    # tail: each bone pitched so the tail's underside follows the ground once it gets there
    names = [f'tail{k}' for k in range(1, len(tail_s))]
    acc = np.eye(3)
    for k, nm in enumerate(names):
        j = SK.idx(nm)
        loc[nm] = rot((0, 0, 1), math.radians(4 * math.sin(k / len(names) * math.pi * 1.2)))
        R, T = fk(loc)
        s0 = tail_s[k + 1]; s1 = tail_s[k + 2] if k + 2 < len(tail_s) else LEN
        under = KB * B(s1) * endround(s1) + .03
        end = T[j] + R[j] @ (bind_axis(s1) - SK.bind[j])
        if end[2] > under + 1e-3 or k < 2:
            # pitch down toward the ground, at most so much per joint
            d = R[j].T @ (np.array([end[0], end[1], under]) - T[j])
            cur = R[j].T @ (end - T[j])
            ang = math.atan2(d[2], math.hypot(d[0], d[1])) - math.atan2(cur[2], math.hypot(cur[0], cur[1]))
            ang = max(ang, math.radians(-16))
            loc[nm] = loc[nm] @ rot((0, 1, 0), ang)
        else:
            R, T = fk(loc)
            cur = R[j].T @ (end - T[j])
            d = np.array([cur[0], cur[1], cur[2] + (under - end[2])])
            ang = math.atan2(d[2], math.hypot(d[0], d[1])) - math.atan2(cur[2], math.hypot(cur[0], cur[1]))
            loc[nm] = loc[nm] @ rot((0, 1, 0), ang)
    return fk(loc)


R_nat, T_nat = natural_pose()


# ================================================================ the photo pose's corrective shape
# Bones alone bring the gecko into the photo's pose; what the photo still shows differently at its
# outline (soft tissue, the exact line of a toe) is a corrective shape that only the photo pose
# blends in, moving the skin within the photo's image plane. The standing pose never sees it.
def raster_xy(X, Y, I, scale=4):
    im = Image.new('L', (PF.PW * scale, PF.PH * scale), 0)
    dr = ImageDraw.Draw(im)
    X, Y = X * scale, Y * scale
    for t in I:
        dr.polygon([(X[t[0]], Y[t[0]]), (X[t[1]], Y[t[1]]), (X[t[2]], Y[t[2]])], fill=255)
    return np.asarray(im) > 127


def sdf(m, scale):
    """signed distance in photo pixels: positive outside"""
    return (ndimage.distance_transform_edt(~m) - ndimage.distance_transform_edt(m)) / scale


def photo_corrective(parts, rounds=8, sc=4):
    from scipy.sparse import coo_matrix
    P = np.vstack([p['P'] for p in parts]); N = np.vstack([p['N'] for p in parts])
    offs = np.cumsum([0] + [len(p['P']) for p in parts])
    I = np.vstack([p['I'] + o for p, o in zip(parts, offs[:-1])])
    J = np.vstack([p['J'] for p in parts]); Wt = np.vstack([p['W'] for p in parts])
    Pp = skin_points(P, J, Wt, R_ph, T_ph); Np = skin_normals(N, J, Wt, R_ph)
    # welded vertices (grid seams and poles are one point)
    key = np.round(P, 5)
    _, wid, inv = np.unique(key, axis=0, return_index=True, return_inverse=True)
    inv = inv.ravel(); nW = inv.max() + 1
    e = np.vstack([I[:, [0, 1]], I[:, [1, 2]], I[:, [2, 0]]])
    e = inv[e]
    A = coo_matrix((np.ones(len(e) * 2), (np.r_[e[:, 0], e[:, 1]], np.r_[e[:, 1], e[:, 0]])), shape=(nW, nW)).tocsr()
    A.data[:] = 1
    deg = np.asarray(A.sum(1)).ravel()
    # the photo's outline, from the matte (sub-pixel)
    al = PF.alpha_matte()
    m4 = ndimage.zoom(al, sc, order=1) > .5
    phi = sdf(m4, sc)
    gy, gx = np.gradient(ndimage.gaussian_filter(phi, 1.0))
    x0, y0, _ = PF.project(Pp)
    view = np.array([0, PF.CE, PF.SE])
    graze = np.abs(Np @ view)
    D = np.zeros((nW, 2))
    samp = lambda img, x, y: ndimage.map_coordinates(img, [y * sc - .5, x * sc - .5], order=1, mode='nearest')
    for it in range(rounds):
        X = x0 + D[inv, 0]; Y = y0 + D[inv, 1]
        mm = raster_xy(X, Y, I, sc)
        psi = sdf(mm, sc)
        f_phi = samp(phi, X, Y); f_psi = samp(psi, X, Y)
        gxv, gyv = samp(gx, X, Y), samp(gy, X, Y)
        gn = np.hypot(gxv, gyv) + 1e-9
        sil = (np.abs(f_psi) < .9) & (graze < .45)
        step = -np.clip(f_phi, -2.5, 2.5)[:, None] * np.c_[gxv / gn, gyv / gn]
        # per welded vertex
        c = np.zeros((nW, 2)); n = np.zeros(nW)
        np.add.at(c, inv[sil], step[sil]); np.add.at(n, inv[sil], 1)
        con = n > 0
        c[con] /= n[con, None]
        F = np.zeros((nW, 2))
        for _ in range(150):
            F = (A @ F) / np.maximum(deg, 1)[:, None]
            F[con] = c[con]
        for _ in range(10):
            F = .5 * F + .5 * (A @ F) / np.maximum(deg, 1)[:, None]
        D += F
        iou = (mm & m4).sum() / (mm | m4).sum()
        print(f'  corrective round {it}: IoU (4x) {iou:.4f}, outline verts {int(con.sum())}, max move {np.abs(D).max():.2f} px')
    ex = np.array([-PF.K, 0, 0]); ey = PF.K * np.array([0, PF.SE, -PF.CE])
    dW = D[inv, 0:1] * ex + D[inv, 1:2] * ey            # in the photo pose's world
    M = np.einsum('nk,nkab->nab', Wt, R_ph[J])
    dB = np.linalg.solve(M, dW[..., None])[..., 0]     # before skinning
    # normals of the corrected shape
    dN = np.zeros_like(N)
    for p, o in zip(parts, offs[:-1]):
        q = grid_part(p['key'], p['P'] + dB[o:o + len(p['P'])], p['nu'], p['nv'], p['J'], p['W'])
        dN[o:o + len(p['P'])] = q['N'] - p['N']
    return dB, dN, dW, offs


MORPH = {}          # part key -> its corrective offsets in the photo pose's world, on the part's grid


# ================================================================ texture atlas
ATLAS_W, ATLAS_H = 2048, 1536


def atlas_rect(key):
    if key == 'body':
        return (0, 0, 2048, 768)
    if key[0] == 'limb':
        i = ('arm', 'leg').index(key[1]) * 2 + (0 if key[2] > 0 else 1)
        return (i * 512, 768, 512, 256)
    if key[0] == 'toe':
        i = (('arm', 'leg').index(key[1]) * 2 + (0 if key[2] > 0 else 1)) * 5 + key[3]
        return ((i % 16) * 128, 1024 + (i // 16) * 64, 128, 64)
    if key[0] == 'eye':
        return ((0 if key[1] > 0 else 1) * 256, 1152, 256, 256)
    if key[0] == 'lid':
        return (512, 1152 + (0 if key[1] > 0 else 1) * 64, 1024, 64)


def part_uv(p):
    x0, y0, w, h = atlas_rect(p['key'])
    nu, nv = p['nu'], p['nv']
    U, V = np.meshgrid(np.linspace(0, 1, nu + 1), np.linspace(0, 1, nv + 1), indexing='ij')
    # texel centres: the grid's u runs along x, v down y; half a texel in from each edge
    x = x0 + .5 + U.ravel() * (w - 1)
    y = y0 + .5 + V.ravel() * (h - 1)
    return np.stack([x / ATLAS_W, y / ATLAS_H], -1)


if __name__ == '__main__' and not os.environ.get('FIT'):
    import gecko_glb
    PARTS = build_parts()
    allP = np.vstack([p['P'] for p in PARTS])
    allI = np.vstack([p['I'] + o for p, o in zip(PARTS, np.cumsum([0] + [len(p['P']) for p in PARTS[:-1]]))])
    allJ = np.vstack([p['J'] for p in PARTS]); allW = np.vstack([p['W'] for p in PARTS])
    dB, dN, dW, OFFS = photo_corrective(PARTS)
    for p, o in zip(PARTS, OFFS[:-1]):
        MORPH[p['key']] = dW[o:o + len(p['P'])].reshape(p['nu'] + 1, p['nv'] + 1, 3)
    Pp = skin_points(allP + dB, allJ, allW, R_ph, T_ph)
    m = raster(Pp, allI)
    m1 = m.reshape(PF.PH, 4, PF.PW, 4).mean((1, 3)) > .5
    ref = PF.MASK
    iou = (ref & m1).sum() / (ref | m1).sum()
    print(f'photo pose vs photo: IoU {iou:.3f}, photo only {int((ref & ~m1).sum())} px, model only {int((~ref & m1).sum())} px')
    vis = np.zeros(ref.shape + (3,), np.uint8) + 30
    vis[ref & m1] = 235; vis[ref & ~m1] = (230, 40, 40); vis[~ref & m1] = (50, 90, 240)
    Image.fromarray(vis).resize((PF.PW * 4, PF.PH * 4), Image.NEAREST).save(os.path.join(HERE, 'renders', 'fit_diff.png'))
    print('verts', len(allP), 'tris', len(allI), 'joints', len(SK.names))

    # ---- texture: the photo where it sees the skin, its mirror on the far side, the rest filled
    import gecko_tex as GT, time
    t0 = time.time()
    TEX, RECTS, SHARE = GT.bake(sys.modules[__name__])
    alb, nrm, mr = GT.atlas(TEX, RECTS, ATLAS_W, ATLAS_H)
    np.save(os.path.join(HERE, 'renders', 'photo_share4.npy'), SHARE.astype(np.float32))
    Image.fromarray((alb * 255).astype(np.uint8)).save(os.path.join(HERE, 'renders', 'albedo.jpg'), quality=90)
    print(f'texture baked in {time.time() - t0:.0f} s')
    to8 = lambda a: np.clip(a, 0, 1)
    images = [(gecko_glb.img_bytes(to8(alb), 'JPEG', quality=90), 'image/jpeg'),
              (gecko_glb.img_bytes(to8(nrm), 'JPEG', quality=92), 'image/jpeg'),
              (gecko_glb.img_bytes(to8(mr), 'JPEG', quality=90), 'image/jpeg')]
    UV = np.vstack([part_uv(p) for p in PARTS])
    allN = np.vstack([p['N'] for p in PARTS])
    Pn = skin_points(allP, allJ, allW, R_nat, T_nat)
    origin = [(Pn[:, 0].max() + Pn[:, 0].min()) / 2, (Pn[:, 1].max() + Pn[:, 1].min()) / 2, 0.0]
    gecko_glb.write(os.path.join(HERE, 'leopard_gecko.glb'), SK.names, SK.parent, np.array(SK.bind),
                    {'natural': (R_nat, T_nat), 'photo': (R_ph, T_ph)}, allP, allN, UV, allI,
                    allJ, allW, images, origin, morph=('photo', dB, dN))
    print('wrote leopard_gecko.glb', os.path.getsize(os.path.join(HERE, 'leopard_gecko.glb')) // 1024, 'KB; ground min z', round(float(Pn[:, 2].min()), 3))
    PF.save_camera(origin, os.path.join(HERE, 'renders', 'camera.json'))


# ================================================================ fitting the shape to the photo (FIT=1)
def photo_iou(scale=2):
    parts = build_parts()
    P = np.vstack([p['P'] for p in parts])
    I = np.vstack([p['I'] + o for p, o in zip(parts, np.cumsum([0] + [len(p['P']) for p in parts[:-1]]))])
    J = np.vstack([p['J'] for p in parts]); W = np.vstack([p['W'] for p in parts])
    Pp = skin_points(P, J, W, R_ph, T_ph)
    m = raster(Pp, I, scale).reshape(PF.PH, scale, PF.PW, scale).mean((1, 3))
    ref = PF.MASK
    inter = np.minimum(m, ref).sum(); uni = np.maximum(m, ref).sum()
    return inter / uni


def fit_shape():
    global R_ph, T_ph
    base_px = {k: list(v['px']) for k, v in PHOTO_LEGS.items()}
    lm = {f'{k}:{sd}:{i}': [0, 0] for (k, sd) in PHOTO_LEGS for i in range(2)}
    shape = dict(SHAPE)
    tp = dict(TAILPOSE)

    def apply():
        SHAPE.update(shape)
        TAILPOSE.update(tp)
        for key, off in lm.items():
            kind, side, i = key.split(':')
            x, y = base_px[(kind, int(side))][int(i)]
            PHOTO_LEGS[(kind, int(side))]['px'][int(i)] = (x + off[0], y + off[1])
        R, T = photo_pose()
        R_ph[:] = R; T_ph[:] = T
        for l in LEGS:
            for k, (b0, t0) in enumerate(l['toes']):
                SK.bind[SK.idx(l['toe_bones'][k])] = b0
        return photo_iou()

    best = apply()
    print(f'  shape fit start: IoU {best:.4f}')
    # the tail first: its line and thickness, continuously (Nelder-Mead)
    from scipy.optimize import minimize

    def tail_cost(x):
        tp['off'] = [[0, 0]] + [[x[2 * i], x[2 * i + 1]] for i in range(len(TAIL_ST) - 1)]
        shape['tail'] = float(np.clip(x[-1], .7, 1.5))
        return -apply()
    x0 = np.r_[np.ravel(TAILPOSE['off'][1:]), shape['tail']]
    simplex = np.vstack([x0] + [x0 + np.eye(len(x0))[i] * (2.5 if i < len(x0) - 1 else .08) for i in range(len(x0))])
    r = minimize(tail_cost, x0, method='Nelder-Mead', options=dict(maxfev=160, initial_simplex=simplex, xatol=.2, fatol=1e-4))
    tail_cost(r.x)
    best = apply()
    print(f'  tail fit: IoU {best:.4f}', np.round(r.x, 2))
    steps = [('shape', k, .08) for k in shape] + [('lm', k, c) for k in lm for c in (0, 1)]
    for rnd in range(4):
        for kind, key, c in steps:
            for sgn in (+1, -1):
                if kind == 'shape':
                    old = shape[key]; shape[key] = float(np.clip(old + sgn * c / (rnd + 1), .7, 1.6))
                elif kind == 'tail':
                    old = tp[key]; tp[key] = float(np.clip(old + sgn * c / (rnd + 1), -6, 6))
                else:
                    old = lm[key][c]; lm[key][c] = int(np.clip(old + sgn * max(1, 2 - rnd), -7, 7))
                sc = apply()
                if sc > best + 1e-5:
                    best = sc
                    break
                if kind == 'shape':
                    shape[key] = old
                elif kind == 'tail':
                    tp[key] = old
                else:
                    lm[key][c] = old
        best = apply()
        print(f'  shape fit round {rnd}: IoU {best:.4f}', {k: round(v, 3) for k, v in shape.items()})
    json.dump({'shape': shape, 'tail': tp, 'landmarks': {k: v for k, v in lm.items() if any(v)}}, open(_fit_path, 'w'), indent=1)
    print('  wrote', _fit_path)


if __name__ == '__main__' and os.environ.get('FIT'):
    fit_shape()
