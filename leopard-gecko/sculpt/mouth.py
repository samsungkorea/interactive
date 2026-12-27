"""the mouth: the skin is parted along the mouth line, lips stay where they are, and a lined cavity with tongue and teeth
goes in behind them.  Runs between export.py and rig.py; adds the jaw weights as the attribute "with_jaw".
Tongue broad and long with a slightly forked tip (Abbate et al. on E. macularius); teeth small, many and all alike."""
import bpy, os
import numpy as np
from mathutils import Vector
from mathutils.geometry import delaunay_2d_cdt
from scipy.ndimage import gaussian_filter, gaussian_filter1d
from scipy.interpolate import LinearNDInterpolator, PchipInterpolator
from scipy.spatial import cKDTree
import sculpt as S
OUT = os.environ.get('OUT', '/tmp/gecko'); ss = S.sstep
bpy.ops.wm.open_mainfile(filepath=OUT + '/model.blend'); sc = bpy.context.scene; lo = bpy.data.objects['leopard_gecko']; me = lo.data
END, BACK = 2.32, 3.10                                              # corner of the mouth; blind end of the cavity
def get(c, n, k, t='f4'): a = np.empty(len(c) * k, t); c.foreach_get(n, a); return a.reshape(-1, k) if k > 1 else a
def final(P):                                                       # sculpt cm -> model m, as in export.py
    N = np.array([-4.6, .01, 2.18]); w = ss(-4.5, -3.2, P[:, 0]) * ss(.95, 1.35, P[:, 2]); return (N + (P - N) * (1 - .07 * w)[:, None] + [10.2, 0, 0]) * .01
def height(P):                                                      # along the axis (the snout runs on a little before it starts), across, above the mouth line
    s, ax, y, z, i = S.axis_coords(P); return s + np.where(i == 0, np.minimum(ax, 0), 0), y, z + S._zs(np.clip(s, S.S0, S.S1)) - S.mouth_z(np.clip(s, 0, 3))
def world(s, y, h):                                                 # along the axis, across, above the mouth line
    f = lambda A: np.stack([np.interp(s, S._t, A[:, k]) for k in range(3)], 1)
    return f(S.CL) + np.minimum(np.asarray(s) - S._t[0], 0)[:, None] * S.TAN[0] + f(S.LAT) * np.asarray(y)[:, None] + f(S.UP) * (h + S.mouth_z(np.clip(s, 0, 3)) - S._zs(np.clip(s, S.S0, S.S1)))[:, None]
def jaw(s, h):                                                      # how much a point goes with the lower jaw: nothing at the corner, further back the lower down
    q = np.clip(-h / .5, 0, 1); a, b = 2.31 + 1.35 * ss(0, 1, q), 1.84 + .35 * q; t = np.clip((s - a) / (b - a), 0, 1); return (ss(0, 1, t) * q + (1 - (1 - t) ** 2.2) * (1 - q)) * (h < 0)

# ---------------------------------------------------------------- part the skin
X, R0, N0 = get(me.vertices, 'co', 3).astype(float), get(me.attributes['rest'].data, 'vector', 3).astype(float), get(me.vertex_normals, 'vector', 3).astype(float)
F = get(me.loops, 'vertex_index', 1, 'i4').reshape(-1, 3); UV = get(me.uv_layers.active.data, 'uv', 2).reshape(-1, 3, 2).astype(float)
# the flat skin of throat and neck has few faces: divided first, without moving anything, so that it can take folds
for _ in range(4):
    s, y, h = height(R0); z_ = (s > .7) & (s < 4.6) & (h < .15) & (np.abs(S.trunk(R0)) < .15)
    e_ = np.sort(np.stack([F, np.roll(F, -1, 1)], 2), 2); L_ = np.linalg.norm(R0[e_[..., 0]] - R0[e_[..., 1]], axis=2); mk = (L_ > .048) & (z_[e_[..., 0]] | z_[e_[..., 1]])
    ue, inv = np.unique(e_[mk], axis=0, return_inverse=True); print('split', len(ue), end=' ')
    if not len(ue): break
    m_ = np.full(F.shape, -1); m_[mk] = len(X) + inv.ravel(); X, R0, N0 = [np.vstack([A, A[ue].mean(1)]) for A in (X, R0, N0)]; F2, U2 = [F[~mk.any(1)]], [UV[~mk.any(1)]]
    n_ = mk.sum(1); mu = (UV + np.roll(UV, -1, 1)) / 2
    for c in (1, 2, 3):
        f = np.nonzero(n_ == c)[0]; k = np.argmax(mk[f], 1) if c != 2 else (np.argmin(mk[f], 1) + 1) % 3      # c == 2: the two cut edges come first
        o = np.stack([(k + j) % 3 for j in range(3)], 1); v = np.take_along_axis(F[f], o, 1); m = np.take_along_axis(m_[f], o, 1); u = np.take_along_axis(UV[f], o[..., None], 1); w = np.take_along_axis(mu[f], o[..., None], 1)
        A = [v[:, 0], v[:, 1], v[:, 2], m[:, 0], m[:, 1], m[:, 2]]; B_ = [u[:, 0], u[:, 1], u[:, 2], w[:, 0], w[:, 1], w[:, 2]]
        for q in {1: ((0, 3, 2), (3, 1, 2)), 2: ((3, 1, 4), (0, 3, 4), (0, 4, 2)), 3: ((0, 3, 5), (3, 1, 4), (5, 4, 2), (3, 4, 5))}[c]: F2.append(np.stack([A[i] for i in q], 1)); U2.append(np.stack([B_[i] for i in q], 1))
    F, UV = np.vstack(F2), np.vstack(U2)
s, y, h = height(R0); h[np.abs(h) < 1e-5] = 1e-5; up = h > 0
hit = (up[F].any(1) & ~up[F].all(1)) & (s[F].max(1) < END) & (np.abs(S.trunk(R0))[F].max(1) < .15)
V = [X, R0, N0]; nv = len(X); mid, rim, extra = {}, [], [[], [], []]
cut = {}                                                            # edge -> faces that are cut across it
for f in np.nonzero(hit)[0]:
    for a, b in ((0, 1), (1, 2), (2, 0)):
        i, j = F[f, a], F[f, b]
        if up[i] != up[j]: cut.setdefault((min(i, j), max(i, j)), []).append(f)
n = nv
for (i, j), fs in cut.items():
    t = h[i] / (h[i] - h[j]); ends = len(fs) == 1
    for _ in range(1 if ends else 2):
        for e, A in zip(extra, V): e.append(A[i] * (1 - t) + A[j] * t)
    mid[i, j] = (t, n, n if ends else n + 1); n += 1 if ends else 2     # (share, upper copy, lower copy)
print('ends', sum(len(f) == 1 for f in cut.values()), 'cut edges', len(cut), end=' ')
X, R0, N0 = [np.vstack([A, e]) for A, e in zip(V, extra)]
nF, nU, seg = [], [], []
for f in range(len(F)):
    v, u = F[f], UV[f]; m = [mid.get((min(v[k], v[(k + 1) % 3]), max(v[k], v[(k + 1) % 3]))) for k in range(3)]
    c = [k for k in range(3) if m[k]]
    if not c: nF.append(v); nU.append(u); continue
    def at(k):
        a, b = v[k], v[(k + 1) % 3]; t = m[k][0] if a < b else 1 - m[k][0]; return u[k] * (1 - t) + u[(k + 1) % 3] * t
    if len(c) == 1:                                                 # the face just behind the corner: halved, not parted
        k = c[0]; q = m[k][1]; p = at(k); o = (k + 2) % 3; b = (k + 1) % 3
        nF += [[v[k], q, v[o]], [q, v[b], v[o]]]; nU += [[u[k], p, u[o]], [p, u[b], u[o]]]; continue
    k = next(k for k in range(3) if m[k] and m[(k + 2) % 3]); a, b, o = k, (k + 1) % 3, (k + 2) % 3        # corner a alone on its side
    side, other = (1, 2) if up[v[a]] else (2, 1); p, q = at(a), at(o)
    nF += [[v[a], m[a][side], m[o][side]], [m[a][other], v[b], v[o]], [m[a][other], v[o], m[o][other]]]
    nU += [[u[a], p, q], [p, u[b], u[o]], [p, u[o], q]]; seg.append((m[a][1:], m[o][1:]))
nF, nU = np.array(nF), np.array(nU)
# the rim as one line, corner to corner
nb = {}
for a, b in seg: nb.setdefault(a, []).append(b); nb.setdefault(b, []).append(a)
e0 = [a for a in nb if len(nb[a]) == 1]; line = [e0[0]]
while True:
    nx = [q for q in nb[line[-1]] if len(line) < 2 or q != line[-2]]
    if not nx: break
    line.append(nx[0])
line = np.array(line); print('rim', len(line), 'of', len(nb)); assert len(line) == len(nb) and len(e0) == 2
s, y, h = height(R0); low = np.zeros(len(R0), bool); low[line[1:-1, 1]] = True; h = np.where(low, -1e-6, h); h[line[:, 0]] = 1e-6
J = jaw(s, h)
# opened wide, the skin under the chin spans straight from chin to neck: how far each stretch of the underside has to sink for that
GAPE, SAG = np.radians(49), .80; hg = world(np.array([2.85]), [0], np.zeros(1))[0]
trk = S.trunk(R0) > -.2; md = np.nonzero((np.abs(y) < .10) & (h < -.25) & trk & (s > .2) & (s < 5))[0]; md = md[np.argsort(s[md])]
sm = np.linspace(.3, 4.8, 91); zm = np.interp(sm, s[md], R0[md, 2]); xm = np.interp(sm, s[md], R0[md, 0]); hm = np.interp(sm, s[md], h[md]); Jm = jaw(sm, hm)
dx, dz = xm - hg[0], zm - hg[2]; xp = xm + Jm * (dx * np.cos(GAPE) + dz * np.sin(GAPE) - dx); zp = zm + Jm * (dz * np.cos(GAPE) - dx * np.sin(GAPE) - dz)
i0, i1 = np.argmin(np.abs(sm - .75)), np.argmin(np.abs(sm - 4.2)); L = zp[i0] + (zp[i1] - zp[i0]) * (xp - xp[i0]) / (xp[i1] - xp[i0])
need = np.where((sm > .75) & (sm < 4.2), np.maximum(zp - L, 0), 0); need = gaussian_filter1d(need, 2.0); print('throat sinks by at most', need.max().round(2), 'at', sm[need.argmax()].round(2), end='; ')
SK = np.clip(np.interp(s, sm, need, 0, 0) / SAG, 0, .97) * ss(.50, .04, h - np.interp(s, sm, hm)) * trk * (np.abs(s - 2.5) < 2.2); GU, TH = SK * J, SK * (1 - J)
def build(name, X, F, UV, N=None, mat=None, att={}):
    m = bpy.data.meshes.new(name); m.vertices.add(len(X)); m.vertices.foreach_set('co', X.astype('f4').ravel()); m.loops.add(F.size); m.loops.foreach_set('vertex_index', F.astype('i4').ravel())
    m.polygons.add(len(F)); m.polygons.foreach_set('loop_start', np.arange(0, F.size, 3, 'i4')); m.update(calc_edges=True); m.shade_smooth()
    m.uv_layers.new(name='UVMap').data.foreach_set('uv', UV.astype('f4').ravel()); m.materials.append(mat)
    if N is not None: m.attributes.new('custom_normal', 'FLOAT_VECTOR', 'POINT').data.foreach_set('vector', (N / np.linalg.norm(N, axis=1)[:, None]).astype('f4').ravel())
    for k, a in att.items():
        if a.ndim == 1: m.attributes.new(k, 'FLOAT', 'POINT').data.foreach_set('value', a.astype('f4'))
        else: m.attributes.new(k, 'FLOAT_VECTOR', 'POINT').data.foreach_set('vector', a.astype('f4').ravel())
    return m
lo.data = build('leopard_gecko', X, nF, nU, N0, me.materials[0], {'rest': R0, 'with_jaw': J, 'with_throat': TH, 'with_gular': GU})
# folds that only show when the mouth opens (a shape key): slack skin gathers behind the jaw and hangs in rolls round the neck,
# and a double furrow follows the jawbone
a_, zt_, zb_, _, _ = S.sec(np.clip(s, S.S0, S.S1)).T; zl = h + S.mouth_z(np.clip(s, 0, 3)) - S._zs(np.clip(s, S.S0, S.S1)); dn_ = np.clip(-zl / np.abs(zb_), -1, 1)
wob = .05 * np.sin(zl * 5 + s) + .03 * np.sin(y * 4 + 1); fo = np.zeros(len(s)); cr = np.zeros(len(s))
for s0, A_, h_ in ((3.06, .7, .50), (3.38, 1., .15), (3.72, 1., .10), (4.08, .8, .05)):    # a roll swells backwards, then drops into a narrow crease
    t = s + wob * (1 + .4 * np.sin(s0 * 9)) - (s0 + .14 - .46 * ss(.0, 1.05, dn_) ** 1.5); A_ = A_ * ss(h_ - .35, h_ + .1, dn_)
    fo += A_ * (.095 * np.where(t < 0, ss(-.30, -.07, t) * ss(.0, -.07, t), 0) - .060 * np.exp(-(t / .036) ** 2)); cr = np.maximum(cr, .9 * A_ * np.exp(-(t / .038) ** 2))
for h0, A_ in ((-.27, 1.), (-.45, .7)):
    t = h - (h0 * (1 - .62 * ss(1.7, 2.9, s)) + .012 * np.sin(s * 5 + h0 * 20)); q = A_ * ss(.8, 1.5, s) * ss(2.95, 2.6, s) * ss(.35, .6, np.abs(y) / a_)
    fo += q * (.030 * np.exp(-((t - .085) / .050) ** 2) - .036 * np.exp(-(t / .045) ** 2)); cr = np.maximum(cr, .55 * q * np.exp(-(t / .048) ** 2))
on = trk * (np.abs(S.trunk(R0)) < .15); fo *= on; cr *= on; nn_ = N0 / np.linalg.norm(N0, axis=1)[:, None]
uv2 = np.zeros((nF.size, 2), 'f4'); uv2[:, 0] = cr[nF].ravel(); lo.data.uv_layers.new(name='crease').data.foreach_set('uv', uv2.ravel()); lo.data.uv_layers.active_index = 0
lo.shape_key_add(name='shut'); lo.shape_key_add(name='folds').data.foreach_set('co', (X + nn_ * (fo * .0093)[:, None]).astype('f4').ravel())

# ---------------------------------------------------------------- the lining: roof and floor are height fields over one outline, joined behind the corner
rs, ry, _ = height(R0[line[:, 0]]); k = 40; ya, yb, sa, sb = ry[-1], ry[0], rs[-1], rs[0]
th = np.linspace(0, np.pi, k + 2)[1:-1]; bs = (sa + (BACK - sa) * np.sin(th)); by = np.where(th < np.pi / 2, ya, -yb) * np.cos(th) * np.where(np.abs(np.cos(th)) > 0, 1, 0)
O = np.r_[np.c_[rs, ry], np.c_[bs, by]]; nr, no = len(line), len(O)
dn = np.vstack([O + (np.roll(O, -1, 0) - O) * t for t in np.linspace(0, 1, 6)[:-1]]); T = cKDTree(dn)
def inside(p):                                                      # even-odd rule, edge by edge
    p = np.atleast_2d(p); w = np.zeros(len(p), bool)
    for (x0, y0), (x1, y1) in zip(O, np.roll(O, -1, 0)):
        if y0 != y1: w ^= ((y0 > p[:, 1]) != (y1 > p[:, 1])) & (p[:, 0] < x0 + (p[:, 1] - y0) * (x1 - x0) / (y1 - y0))
    return w
g = .042; gx, gy = np.meshgrid(np.arange(-.45, 3.2, g), np.arange(-1.4, 1.4, g)); gx = gx + g / 2 * (np.arange(len(gy)) % 2)[:, None]; G = np.c_[gx.ravel(), gy.ravel()]
G = G[inside(G)]; G = G[T.query(G)[0] > .105]; rg = []
tn = np.roll(O, -3, 0) - np.roll(O, 3, 0); nn = np.c_[-tn[:, 1], tn[:, 0]]; nn /= np.linalg.norm(nn, axis=1)[:, None]
if not inside(O[nr // 2] + .05 * nn[nr // 2]): nn = -nn
for d in (.02, .045, .075): q = (O + nn * d)[::1 if d < .04 else 2]; rg.append(q[inside(q) & (T.query(q)[0] > d * .8)])
P2 = np.vstack([O, *rg, G]); c = delaunay_2d_cdt([Vector(p) for p in P2], [(i, (i + 1) % no) for i in range(no)], [], 1, 1e-7); assert len(c[0]) == len(P2), (len(c[0]), len(P2))
P2 = np.array([tuple(p) for p in c[0]]); Fs = np.array([f for f in c[2] if len(f) == 3]); D = T.query(P2)[0]; D[:no] = 0; ps, py = P2.T
eye = [np.array(e) for e in np.load(OUT + '/sculpt.npz')['eye_c']]; ER = float(np.load(OUT + '/sculpt.npz')['eye_r']) + .03
hu = .080 * ss(0, .045, D) + .15 * ss(.09, .65, D) - .012 * np.exp(-((D - .10) / .03) ** 2) + .03 * np.exp(-(py / .035) ** 2) * ss(.75, .95, ps) * ss(1.75, 1.45, ps)       # gum, vault, the cleft in the palate
hd = -.060 * ss(0, .04, D) - .20 * ss(.08, .38, D)
top, bot = world(ps, py, hu), world(ps, py, hd)
for e in eye:                                                       # the eyeballs rest on the roof of the mouth and dent it
    r = np.hypot(top[:, 0] - e[0], top[:, 1] - e[1]); lim = np.where(r < ER, e[2] - np.sqrt(np.maximum(ER ** 2 - r ** 2, 0)), 9); q = .5 + .5 * np.clip((lim - top[:, 2]) / .04, -1, 1); k_ = (r < ER) & (D > 0)
    top[k_, 2] = (lim * (1 - q) + top[:, 2] * q - .04 * q * (1 - q))[k_]
shared = np.arange(no) >= nr; wl = np.where(D > 0, jaw(ps, -np.minimum(.5, .001 + D * 1.3)), jaw(ps, np.full(len(ps), -1e-6))); wl[:no][shared] = 0; wl[[0, nr - 1]] = 0
parts = []                                                          # points, faces, uv, weight
def opened(P, w):                                                   # as it stands with the mouth wide open; and the matrices that take it there
    c, s_ = np.cos(GAPE), np.sin(GAPE); Rj = np.array([[c, 0, s_], [0, 1, 0], [-s_, 0, c]]); M = np.eye(3) + w[:, None, None] * (Rj - np.eye(3)); return hg + np.einsum('nij,nj->ni', M, P - hg), M
def add(P, F, uv, w, fix=None):                                     # shaded for the open mouth, which is the only time it is seen
    Q, M = opened(P, np.asarray(w, float)); fn = np.cross(Q[F[:, 1]] - Q[F[:, 0]], Q[F[:, 2]] - Q[F[:, 0]]); n = np.zeros_like(P)
    for k in range(3): np.add.at(n, F[:, k], fn)
    n = np.linalg.solve(M, n[..., None])[..., 0]; parts.append((P, F, uv, w, fix, n / np.maximum(np.linalg.norm(n, axis=1), 1e-12)[:, None]))
A = lambda s, y, tx, ty: np.c_[tx + (.02 + (s + .45) / 3.75 * .96) / 2, ty + (.5 + y / 2.9) / 2]        # one quarter of the sheet each, lying flat
fw = np.cross(top[Fs[:, 1]] - top[Fs[:, 0]], top[Fs[:, 2]] - top[Fs[:, 0]])[:, 2].sum() > 0; Fu, Fd = (Fs[:, ::-1], Fs) if fw else (Fs, Fs[:, ::-1])
fixu = X[np.r_[line[:, 0]]]; add(top, Fu, A(ps, py, 0, .5), np.zeros(len(ps)), fixu); add(bot, Fd, A(ps, py, .5, .5), wl, X[line[:, 1]])
# tongue: broad and fleshy, thin and faintly forked at the tip, a shallow furrow along it
na, nbk = 60, 33; a = np.linspace(0, 1, na); b = np.linspace(-1, 1, nbk); a, b = [q.ravel() for q in np.meshgrid(a, b, indexing='ij')]
ts = .17 + 2.28 * a ** 1.35; wd = np.interp(ts, [.1, .5, .8, 1.2, 1.7, 2.1, 2.45], [.30, .37, .43, .50, .56, .48, .30]) * np.sqrt(np.clip(1 - np.clip((.55 - ts) / .38, 0, 1) ** 2, 0, 1)); ty = wd * np.sin(b * np.pi / 2)
tk = np.interp(ts, [.1, .3, .6, 1.0, 1.6, 2.1, 2.45], [.03, .07, .13, .17, .20, .13, -.05]); pr = np.clip(1 - np.abs(np.sin(b * np.pi / 2)) ** 2.0, 0, 1) ** .60
hh = np.interp(ts, [.1, .3, .7], [-.10, -.13, -.275]) + tk * pr - .016 * np.exp(-(ty / .05) ** 2) * ss(.15, .45, ts); ts = ts + .075 * np.exp(-(ty / .055) ** 2) * ss(.35, .10, ts)
q = np.arange(na * nbk).reshape(na, nbk); Ft = np.r_[np.c_[q[:-1, :-1].ravel(), q[1:, :-1].ravel(), q[1:, 1:].ravel()], np.c_[q[:-1, :-1].ravel(), q[1:, 1:].ravel(), q[:-1, 1:].ravel()]]
Pt = world(ts, ty, hh); fl = np.cross(Pt[Ft[:, 1]] - Pt[Ft[:, 0]], Pt[Ft[:, 2]] - Pt[Ft[:, 0]])[:, 2].sum() < 0; add(Pt, Ft[:, ::-1] if fl else Ft, A(ts, ty, 0, 0), np.nan_to_num(LinearNDInterpolator(P2, wl)(ts, ty)))      # it rides on the floor beneath it
# the cheek: a thick web of skin between the jaws in front of the corner. Shut, it lies folded flat between the lips
nu, nv_, nt_ = 26, 40, 8; sv = np.linspace(0, 1, nv_); tgt = gaussian_filter1d(PchipInterpolator([0, .10, .27, .47, .70, .90, 1], [1.42, 1.15, .95, .98, .88, .82, .84])(sv), 1.2, mode='nearest')      # how far before the hinge the edge stands, from upper lip to lower
sg_ = np.linspace(1.2, 2.29, 120); rg_ = world(sg_, np.zeros(120), np.zeros(120)); se = []
for v, f in zip(sv, tgt): x_ = opened(rg_, v * jaw(sg_, np.full(120, -1e-6)))[0][::-1, 0] - hg[0]; se.append(np.interp(f, np.maximum.accumulate(x_) + 1e-6 * np.arange(120), sg_[::-1]))
se = gaussian_filter1d(np.array(se), 1.2, mode='nearest')
for side in (0, 1):
    q = O[:nr] if side == 0 else O[:nr][::-1]; q = q[np.argsort(q[:nr // 2, 0])] if q[0, 0] < q[nr // 2, 0] else q[:nr // 2][::-1]; edge_y = lambda x: np.interp(x, q[:, 0], gaussian_filter1d(q[:, 1], 7, mode='nearest')); sg = np.sign(q[-1, 1])
    g_, w_, uv_ = [], [], []
    for k in range(2 * nu + nt_):                                   # outer face from the corner forward, round the edge, inner face back
        if k < nu: f_, inn, fwd_ = k / (nu - 1), .004, 0
        elif k < nu + nt_: an = np.pi * (k - nu + .5) / nt_; f_, inn, fwd_ = 1, .004 + .034 * (1 - np.cos(an)), .034 * np.sin(an)
        else: f_, inn, fwd_ = 1 - (k - nu - nt_) / (nu - 1), .072, 0
        sp = 2.312 + (se - 2.312) * f_ - fwd_; sr = np.maximum(sp, .3); inn_ = np.maximum(inn * np.minimum(1, .15 + 3 * (2.315 - sr)), .028 * np.minimum(1, 12 * np.minimum(sv, 1 - sv)))
        g_.append(world(sp, edge_y(sr) - sg * inn_, .016 * (.5 - sv) * np.minimum(1, 12 * np.minimum(sv, 1 - sv)))); w_.append(sv * jaw(sr, np.full(nv_, -1e-6))); uv_.append(np.c_[np.full(nv_, .80 + .17 * (f_ if k < nu else 1)), .05 + .4 * sv])
    m_ = len(g_); q = np.arange(m_ * nv_).reshape(m_, nv_); f = np.r_[np.c_[q[:-1, :-1].ravel(), q[1:, :-1].ravel(), q[1:, 1:].ravel()], np.c_[q[:-1, :-1].ravel(), q[1:, 1:].ravel(), q[:-1, 1:].ravel()]]
    G_, w_ = np.vstack(g_), np.concatenate(w_); Q, _ = opened(G_, w_); k = q[nu // 2, nv_ // 2]; nrm = np.cross(Q[q[nu // 2 + 1, nv_ // 2]] - Q[k], Q[q[nu // 2, nv_ // 2 + 1]] - Q[k]); add(G_, f if nrm[1] * sg > 0 else f[:, ::-1], np.vstack(uv_), w_)
# teeth: one even row on each jaw, just behind the lip
ln = np.r_[0, np.cumsum(np.linalg.norm(np.diff(O[:nr], axis=0), axis=1))]; rng = np.random.default_rng(5)
So = np.c_[gaussian_filter1d(O[:nr, 0], 3, mode='nearest'), gaussian_filter1d(O[:nr, 1], 3, mode='nearest')]
for upper, inset in ((True, .050), (False, .066)):
    for l in np.arange(0, ln[-1], .048) + (0 if upper else .024):
        p = np.array([np.interp(l, ln, So[:, k]) for k in (0, 1)])
        if p[0] > 1.62: continue
        t = np.array([np.interp(l, ln, tn[:nr, k]) for k in (0, 1)]); t /= np.linalg.norm(t); ni = np.array([np.interp(l, ln, nn[:nr, k]) for k in (0, 1)]); ni /= np.linalg.norm(ni)
        o = p + ni * inset; H = (.050 if upper else .042) * rng.uniform(.82, 1.08) * (1 - .35 * ss(1.2, 1.8, p[0])); sg = -1 if upper else 1; h0 = .072 if upper else -.058; pts = []
        for z_, r_ in ((-.02, .013), (.25, .013), (.62, .0095), (.88, .005)):
            for k in range(7): an = 2 * np.pi * k / 7; pts.append([*(o + t * r_ * np.cos(an) + ni * (r_ * np.sin(an) + .016 * max(z_, 0) ** 2)), h0 + sg * z_ * H])
        pts.append([*(o + ni * .017), h0 + sg * H]); pts = np.array(pts); f = []
        for r_ in range(3):
            for k in range(7): i, j = r_ * 7 + k, r_ * 7 + (k + 1) % 7; f += [[i, j, j + 7], [i, j + 7, i + 7]]
        f += [[21 + k, 21 + (k + 1) % 7, 28] for k in range(7)]; f = np.array(f); Pw = world(*pts.T); c_ = Pw.mean(0); out = np.einsum('ij,ij->i', np.cross(Pw[f[:, 1]] - Pw[f[:, 0]], Pw[f[:, 2]] - Pw[f[:, 0]]), Pw[f].mean(1) - c_).sum() < 0
        v_ = np.r_[np.repeat([0, .25, .62, .88], 7), 1]; add(Pw, f[:, ::-1] if out else f, np.c_[np.full(29, .75), .05 + .4 * v_], np.full(29, 0 if upper else jaw(p[:1], np.array([-.08]))[0]))
off = 0; PP, FF, UU, WW, NN = [], [], [], [], []
for P, F_, uv, w, fix, n in parts:
    Z = final(P)
    if fix is not None: Z[:nr] = fix; Z[nr:no] = final(world(O[nr:, 0], O[nr:, 1], np.zeros(no - nr)))
    d = S.trunk(P[no:] if fix is not None else P[np.tile(np.minimum(sv, 1 - sv) > .08, len(P) // nv_)] if len(P) == (2 * nu + nt_) * nv_ else P); print(round(d.max(), 3), end=' ') if len(P) > 40 else None; worst = max(globals().get('worst', -9), d.max())
    PP.append(Z); FF.append(F_ + off); UU.append(uv); WW.append(w); NN.append(n); off += len(P)
PP, FF, UU, WW = np.vstack(PP), np.vstack(FF), np.vstack(UU), np.concatenate(WW)

# ---------------------------------------------------------------- colour: pink and moist, deeper towards the throat
n = 1024; hf = n // 2; img = np.zeros((n, n, 3)); rng = np.random.default_rng(8); px = (np.arange(hf) + .5) / hf; sx = (px - .02) / .96 * 3.75 - .45; yy = (px - .5) * 2.9; sx, yy = np.meshgrid(sx, yy)
nz = lambda a, b=None: (lambda q: q / q.std())(gaussian_filter(rng.standard_normal((hf, hf)), (a, b or a)))
DD = T.query(np.c_[sx.ravel(), yy.ravel()])[0].reshape(hf, hf); DD[~inside(np.c_[sx.ravel(), yy.ravel()]).reshape(hf, hf)] = 0
mix = lambda a, b, t: np.asarray(a) * (1 - t[..., None]) + np.asarray(b) * t[..., None]
deep = ss(.9, 2.6, sx + .25 * np.abs(yy)); lip, pink, dark = [.90, .70, .66], [.76, .44, .42], [.33, .07, .065]
roof = mix(mix(lip, pink, ss(.0, .10, DD)), dark, deep); roof = roof * (1 + .02 * nz(5) + .02 * nz(2, 9))[..., None]
roof = mix(roof, [.36, .13, .14], .75 * np.exp(-(yy / .022) ** 2) * ss(.78, .95, sx) * ss(1.7, 1.45, sx))
flr = mix(mix(lip, [.74, .42, .41], ss(.0, .16, DD)), dark, deep); cheek = ss(1.6, 2.1, sx) * ss(.42, .05, DD); flr = mix(flr, [.86, .62, .58], .35 * cheek); roof = mix(roof, [.80, .52, .49], .2 * cheek); skin_ = ss(1.40, 1.60, sx) * ss(2.6, 2.4, sx) * ss(.075, .045, DD); cx = np.minimum(np.hypot(sx - O[0, 0], yy - O[0, 1]), np.hypot(sx - O[nr - 1, 0], yy - O[nr - 1, 1])); skin_ = np.maximum(skin_, ss(.20, .10, cx)); flr, roof = mix(flr, [.90, .76, .70], skin_), mix(roof, [.90, .66, .61], skin_); flr = flr * (1 + .025 * nz(5))[..., None]
wt = np.interp(sx, [.1, .5, .8, 1.2, 1.7, 2.1, 2.45], [.30, .37, .43, .50, .56, .48, .30]); ed = np.clip(np.abs(yy) / wt, 0, 1)
ton = mix([.84, .54, .51], [.74, .42, .41], ed ** 3); ton = mix(ton, [.80, .33, .37], .75 * ss(1.05, .35, sx)); ton = mix(ton, dark, ss(1.15, 2.2, sx)); ton = mix(ton, [.72, .38, .39], .35 * np.exp(-(yy / .03) ** 2) * ss(.5, .8, sx)); ton = ton * (1 + .018 * nz(1.6) + .02 * nz(6))[..., None]
v_ = np.clip((px - .1) / .8, 0, 1)[:, None] * np.ones(hf); too = mix([.86, .66, .60], [.93, .88, .80], ss(.1, .5, v_))
vv, uu = np.meshgrid(np.clip((px - .1) / .8, 0, 1), np.clip((px - .6) / .34, 0, 1), indexing='ij')
web = mix([.90, .79, .73], [.90, .64, .59], ss(.35, .0, vv) * .9); web = mix(web, [.88, .62, .57], .6 * ss(.80, 1., uu)); web = web * (1 + .02 * nz(22))[..., None]; too = np.where((px > .56)[None, :, None], web, too)
img[hf:, :hf], img[hf:, hf:], img[:hf, :hf], img[:hf, hf:] = roof, flr, ton, too
im = bpy.data.images.new('mouth', n, n, alpha=False); im.pixels.foreach_set(np.dstack([np.clip(img, 0, 1), np.ones((n, n))]).astype('f4').ravel()); im.pack()
mt = bpy.data.materials.new('mouth'); mt.use_nodes = True; mt.use_backface_culling = True; t = mt.node_tree.nodes.new('ShaderNodeTexImage'); t.image = im; q = mt.node_tree.nodes['Principled BSDF']
mt.node_tree.links.new(t.outputs[0], q.inputs['Base Color']); q.inputs['Roughness'].default_value = .50
o = bpy.data.objects.new('mouth', build('mouth', PP, FF, UU[FF], np.vstack(NN), mt, {'with_jaw': WW})); sc.collection.objects.link(o)
print('lining: highest point against the skin', round(worst, 3), 'tris', len(FF)); assert worst < 0, 'pokes through the skin'; bpy.ops.wm.save_as_mainfile(filepath=OUT + '/model.blend')
