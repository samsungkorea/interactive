"""The gecko's skin as one signed distance field, sculpted from smooth primitives, meshed with
marching cubes. Standing pose. Model axes: cm, snout at X=0, body along -X, Z up, +Y right.

  trunk, neck and tail: an elliptical sweep along the posed spine (side profile from the side photo,
                        widths from the top-view photo)
  head:                 skull, snout, lower jaw, jaw muscles behind the eyes, throat, eye mounds with
                        the sockets opened, nostrils and ear openings cut in
  legs:                 round cones shoulder/hip - muscle - elbow/knee - forearm/calf - wrist/ankle,
                        a flat palm/sole; every piece blended smoothly into the next
Toes are added in Blender (thin, they need a finer surface than this field).
"""
import contextlib, io, math, os, sys
import numpy as np
from scipy.spatial import cKDTree

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
with contextlib.redirect_stdout(io.StringIO()):
    import rig_gecko as RG


def smin(a, b, k):
    if k <= 0:
        return np.minimum(a, b)
    h = np.clip(k - np.abs(a - b), 0, None) / k
    return np.minimum(a, b) - h * h * k / 4


def smax(a, b, k):
    return -smin(-a, -b, k)


# ---------------------------------------------------------------- frames
J_HEAD = RG.J_HEAD
R_H, T_H, B_H = RG.R_nat[J_HEAD], RG.T_nat[J_HEAD], RG.SK.bind[J_HEAD]


def head_to_world(p):
    return (np.asarray(p, float) - B_H) @ R_H.T + T_H


def world_to_head(P):
    return (P - T_H) @ R_H + B_H


# ---------------------------------------------------------------- primitives (in a given frame)
def ellipsoid(P, c, r):
    q = (P - np.asarray(c)) / np.asarray(r)
    k0 = np.linalg.norm(q, axis=-1)
    k1 = np.linalg.norm(q / np.asarray(r), axis=-1)
    return k0 * (k0 - 1) / np.maximum(k1, 1e-9)


def round_cone(P, a, b, ra, rb):
    a, b = np.asarray(a, float), np.asarray(b, float)
    ba = b - a
    L2 = ba @ ba
    t = np.clip(((P - a) @ ba) / L2, 0, 1)
    d = np.linalg.norm(P - (a + t[..., None] * ba), axis=-1)
    return d - (ra + (rb - ra) * t)


# ---------------------------------------------------------------- the trunk sweep
S0_SWEEP = 2.4
_s = np.linspace(S0_SWEEP, RG.LEN - .02, 700)
_J, _W = RG.axial_weights(_s)
_C = RG.skin_points(RG.bind_axis(_s) + RG.head_offset(_s), _J, _W, RG.R_nat, RG.T_nat)
_R = np.einsum('nk,nkab->nab', _W, RG.R_nat[_J])
_TAN = _R @ np.array([-1.0, 0, 0]); _LAT = _R @ np.array([0, 1.0, 0]); _UP = _R @ np.array([0, 0, 1.0])
_g = RG.endround(_s) * (.35 + .65 * np.clip((_s - S0_SWEEP) / 1.4, 0, 1) ** .7)      # tapers away inside the head
_A = RG.A(_s) * _g; _Bt = RG.B(_s) * _g; _Bb = _Bt * RG.KB; _N = RG.EXP(_s)
_tree = cKDTree(_C)


_H = (_s[1] - _s[0]) * 2.5          # thick enough to leave no gaps on the outside of the bends


def sweep(P, k=44):
    """union of thin elliptical slabs, one per spine sample: continuous where the profile pinches
    (a single nearest sample jumps there and leaves a crease)"""
    _, I = _tree.query(P, k=k)
    best = np.full(len(P), 1e3)
    for j in range(k):
        i = I[:, j]
        d = P - _C[i]
        lx = np.einsum('ij,ij->i', d, _TAN[i]); ly = np.einsum('ij,ij->i', d, _LAT[i]); lz = np.einsum('ij,ij->i', d, _UP[i])
        a = np.maximum(_A[i], .02)
        tb = np.clip(lz / np.maximum(_Bt[i], .05) / .6 * .5 + .5, 0, 1); tb = tb * tb * (3 - 2 * tb)
        b = np.maximum(_Bb[i] + (_Bt[i] - _Bb[i]) * tb, .02); n = 2.0 + (_N[i] - 2.0) * .5
        f = (np.abs(ly) / a) ** n + (np.abs(lz) / b) ** n
        e = (f ** (1 / n) - 1) * np.minimum(a, b)
        ax = np.abs(lx) - _H
        ax = np.where(i == 0, np.maximum(-lx, ax * 0 - _H), ax)           # the front end: open toward the head only
        dist = np.where(e > 0, np.sqrt(np.maximum(e, 0) ** 2 + np.maximum(ax, 0) ** 2), np.maximum(e, ax))
        best = np.minimum(best, dist)
    return best


# ---------------------------------------------------------------- head (in the head bone's bind frame)
Z0 = RG.Z0
EYE_C = np.array([-2.15, .76, 2.98])
EYE_R = .44
EYE_OUT = np.array([.25, 1.0, .25]) / np.linalg.norm([.25, 1.0, .25])      # eyes look out, a little forward and up


def head(Pw):
    P = world_to_head(Pw)
    y = np.abs(P[:, 1])
    Q = np.c_[P[:, 0], y, P[:, 2]]                                          # left = right
    skull = ellipsoid(Q, (-2.65, 0, 2.78), (1.6, 1.0, .82))
    snout = ellipsoid(Q, (-1.1, 0, 2.5), (1.18, .70, .64))
    d = smin(skull, snout, .5)
    jaw = ellipsoid(Q, (-2.1, 0, 2.08), (2.05, 1.0, .48))
    d = smin(d, jaw, .35)
    cheek = ellipsoid(Q, (-3.15, .88, 2.32), (.95, .48, .68))               # jaw muscles: the broad back of the head
    d = smin(d, cheek, .4)
    throat = ellipsoid(Q, (-3.7, 0, 1.85), (1.35, .92, .48))
    d = smin(d, throat, .5)
    # eye mound and socket: the eyeball (a separate object) fills the opening
    mound = ellipsoid(Q, EYE_C, (.64, .47, .54))
    d = smin(d, mound, .3)
    # the lid opening: an almond, longer than high
    socket = ellipsoid(Q, EYE_C + EYE_OUT * .42, (.44, .40, .31))
    d = smax(d, -socket, .05)
    # the mouth: a fine groove along the lip line, the lips swelling a little on either side
    lx = np.array([.05, -.5, -1.2, -2.0, -2.7, -3.15]); lz = np.array([2.16, 2.18, 2.22, 2.27, 2.27, 2.18])
    zl = np.interp(-P[:, 0], -lx, lz)
    inm = np.clip((P[:, 0] - (-3.2)) / .15, 0, 1)
    dz = P[:, 2] - zl
    d = d + inm * (.06 * np.exp(-(dz / .035) ** 2) - .02 * np.exp(-((np.abs(dz) - .09) / .05) ** 2))
    # a brow ridge over the eye and a raised lid rim around the opening
    v = Q - (EYE_C + EYE_OUT * .42)
    rim = np.sqrt((v[:, 0] / .42) ** 2 + (v[:, 1] / .40) ** 2 + (v[:, 2] / .30) ** 2)
    d = d - .05 * np.exp(-((rim - 1.12) / .14) ** 2)
    # nostrils, ear openings
    d = smax(d, -ellipsoid(Q, (-.16, .30, 2.78), (.07, .06, .055)), .03)
    d = smax(d, -ellipsoid(Q, (-4.12, 1.12, 2.42), (.12, .11, .19)), .04)
    return d


# ---------------------------------------------------------------- legs
def leg_chain(leg):
    S, E, W, Pm = leg['J']
    k, side = leg['kind'], leg['side']
    sc = RG.SHAPE[k]
    r = np.array([.50, .37, .27, .20] if k == 'arm' else [.66, .45, .31, .22]) * sc
    S_in = S + np.array([0, -side * .45, .2])
    mid_u = (S + E) / 2 + np.array([0, 0, .04])
    mid_l = E + (W - E) * .33
    palm = Pm + np.array([0, 0, -.03])
    return [(S_in, S, r[0] * 1.05, r[0]), (S, mid_u, r[0], r[0] * .8), (mid_u, E, r[0] * .8, r[1]),
            (E, mid_l, r[1], r[1] * 1.05), (mid_l, W, r[1] * 1.05, r[2]), (W, palm, r[2], r[3])], palm, r


def legs(P):
    d = np.full(len(P), 1e3)
    for leg in RG.LEGS:
        chain, palm, r = leg_chain(leg)
        dl = np.full(len(P), 1e3)
        for a, b, ra, rb in chain:
            dl = smin(dl, round_cone(P, a, b, ra, rb), .12)
        # the palm / sole: broad and flat, under the toes' bases
        bases = np.array([b0 for b0, t0 in leg['toes']])
        cen = (palm + bases.mean(0)) / 2
        span = np.linalg.norm(bases - cen, axis=1).max()
        dl = smin(dl, ellipsoid(P, cen + np.array([0, 0, .02]), (span * .85, span * .85, r[3] * .55)), .15)
        d = np.minimum(d, dl)
    return d


# ---------------------------------------------------------------- the whole field
def field(P):
    d = sweep(P)
    d = smin(d, head(P), .7)
    d = smin(d, legs(P), .3)
    return d


def mesh(voxel=.03, pad=.5):
    from skimage.measure import marching_cubes
    pts = [_C, head_to_world(np.array([[0.3, 0, 2.5], [-4.5, 0, 2.5], [-2, 1.5, 3.8], [-2, -1.5, 1.2]]))]
    for leg in RG.LEGS:
        pts.append(np.array(leg['J'])); pts.append(np.array([t for b, t in leg['toes']]))
    allp = np.vstack(pts)
    lo = allp.min(0) - 2.0; hi = allp.max(0) + 2.0
    lo[2] = max(lo[2], -.6)
    HC = head_to_world(np.array([-2.2, 0, 2.5]))
    xs = np.arange(lo[0], hi[0], voxel); ys = np.arange(lo[1], hi[1], voxel); zs = np.arange(lo[2], hi[2], voxel)
    vol = np.empty((len(xs), len(ys), len(zs)), np.float32)
    YY, ZZ = np.meshgrid(ys, zs, indexing='ij')
    for i, x in enumerate(xs):
        P = np.c_[np.full(YY.size, x), YY.ravel(), ZZ.ravel()]
        # only points that can be near the skin are evaluated exactly
        near = _tree.query(P, distance_upper_bound=3.2)[0] < 3.2
        lg = np.zeros(len(P), bool)
        for leg in RG.LEGS:
            q = np.vstack([np.array(leg['J']), np.array([b for b, t in leg['toes']])])
            lg |= (np.min(np.linalg.norm(P[:, None, :] - q[None], axis=-1), axis=1) < 2.0)
        ev = near | lg | (np.linalg.norm(P - HC, axis=1) < 3.5)
        out = np.full(len(P), 1.0, np.float32)
        if ev.any():
            out[ev] = field(P[ev])
        vol[i] = out.reshape(YY.shape)
    V, F, Nn, _ = marching_cubes(vol, 0.0, spacing=(voxel, voxel, voxel))
    V = V + lo
    return V, F


if __name__ == '__main__':
    import time
    t = time.time()
    V, F = mesh(float(os.environ.get('VOXEL', .03)))
    np.savez_compressed(os.environ.get('SDF_OUT', '/tmp/gecko_sdf.npz'), V=V.astype(np.float32), F=F.astype(np.int32),
                        eye_c=np.array([head_to_world(EYE_C), head_to_world(EYE_C * [1, -1, 1])]),
                        eye_out=np.array([R_H @ EYE_OUT, R_H @ (EYE_OUT * [1, -1, 1])]))
    print(f'sdf mesh {len(V)} verts {len(F)} tris in {time.time() - t:.0f} s')
