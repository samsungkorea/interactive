"""Texture of the rigged gecko (colour, normal and roughness atlas).

Where the reference photo's camera looks at the skin (photo pose, facing the camera, not hidden)
the colour is the photo's, divided by the light the viewer puts on that surface, so that the
model rendered in the photo's pose and camera gives the photo back. The far side takes the near
side's colour at its mirror point (the model is symmetric). What the photo never shows (top of
the back and head, belly, insides of the legs, undersides of the toes) continues the photo's
ground colour smoothly and carries leopard-gecko pattern made the same way as the photo's.
"""
import math, os
import numpy as np
from scipy import ndimage
from scipy.spatial import cKDTree

SS = 4                       # photo raster supersampling (the render-and-compare loop's resolution)


def to_lin(c):
    c = np.clip(c, 0, 1)
    return np.where(c <= .04045, c / 12.92, ((c + .055) / 1.055) ** 2.4)


def to_srgb(c):
    c = np.clip(c, 0, 1)
    return np.where(c <= .0031308, c * 12.92, 1.055 * c ** (1 / 2.4) - .055)


def srgb(c):
    return to_lin(np.asarray(c, float) / 255)


def smooth(a, b, x):
    t = np.clip((np.asarray(x, float) - a) / (b - a), 0, 1)
    return t * t * (3 - 2 * t)


def unit(v):
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-12)


def mix(a, b, t):
    t = np.asarray(t, float)
    if t.ndim == a.ndim - 1:
        t = t[..., None]
    return a * (1 - t) + b * t


# ---------------------------------------------------------------- noise
_rng = np.random.default_rng(5)
_perm = np.concatenate([_rng.permutation(256)] * 2)
_grad = _rng.random(256)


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
    s, a, tot = 0.0, .5, 0.0
    for o in range(oct):
        s = s + a * vnoise(p * (2 ** o) + o * 17.3)
        tot += a; a *= .5
    return s / tot


# ---------------------------------------------------------------- fill
def push_pull(val, wt, wrap_v=False):
    """fill where wt is 0 from where it is 1: smooth, by a pyramid of weighted averages"""
    levels = [(val * wt[..., None], wt)]
    while min(levels[-1][1].shape) > 2:
        v, w = levels[-1]
        h, ww = w.shape
        h2, w2 = h // 2 * 2, ww // 2 * 2
        v = v[:h2, :w2].reshape(h2 // 2, 2, w2 // 2, 2, -1).sum((1, 3))
        w = w[:h2, :w2].reshape(h2 // 2, 2, w2 // 2, 2).sum((1, 3))
        levels.append((v, np.minimum(w, 1.0) if False else w))
    # from the coarsest up: what a level does not know comes from the level above
    v, w = levels[-1]
    cur = v / np.maximum(w, 1e-9)[..., None]
    for v, w in levels[-2::-1]:
        h, ww = w.shape
        up = ndimage.zoom(cur, (h / cur.shape[0], ww / cur.shape[1], 1), order=1, mode='nearest')
        known = v / np.maximum(w, 1e-9)[..., None]
        a = np.clip(w, 0, 1)[..., None]
        cur = known * a + up * (1 - a)
    return cur


# ---------------------------------------------------------------- geometry per texel
def texel_geometry(G, sf, rect, R, T, step=4):
    """bind and photo-pose position and normal of every texel of one part (computed on a grid one
    `step` coarser and interpolated), with the part's surface info"""
    x0, y0, w, h = rect
    gw, gh = max(16, w // step) + 1, max(12, h // step) + 1
    U, V = np.meshgrid(np.linspace(0, 1, gw), np.linspace(0, 1, gh), indexing='xy')     # (gh, gw)
    P, info = sf['f'](U.ravel(), V.ravel())
    J, W = sf['w'](U.ravel(), V.ravel(), info)
    Pg = P.reshape(gh, gw, 3)
    Pu = np.gradient(Pg, axis=1); Pv = np.gradient(Pg, axis=0)
    Pv[0] = Pg[1] - Pg[-2]; Pv[-1] = Pv[0]                      # v wraps round
    N = unit(np.cross(Pu, Pv)).reshape(-1, 3)
    ctr = np.repeat(Pg.mean(0, keepdims=True), gh, 0).reshape(-1, 3)
    if sf['key'] == 'body':
        ctr = G.bind_axis(info['s']) + G.head_offset(info['s'])
    N = N * np.sign(np.sum(N * (P - ctr), -1) + 1e-12)[:, None]
    bad = np.linalg.norm(np.cross(Pu, Pv), axis=-1).ravel() < 1e-10    # poles: the axis direction
    if bad.any():
        N[bad] = unit(P[bad] - ctr[bad] + 1e-9)
    Pp = G.skin_points(P, J, W, R, T)
    Np = G.skin_normals(N, J, W, R)
    mg = getattr(G, 'MORPH', {}).get(sf['key'])
    if mg is not None:            # the photo pose's corrective shape (grid indexed [u, v])
        uu, vv = U.ravel() * (mg.shape[0] - 1), V.ravel() * (mg.shape[1] - 1)
        Pp = Pp + np.stack([ndimage.map_coordinates(mg[..., k], [uu, vv], order=1, mode='nearest') for k in range(3)], -1)
    # texel centres in this grid's coordinates
    ii, jj = np.meshgrid(np.arange(w), np.arange(h), indexing='xy')
    cx = ii / (w - 1) * (gw - 1); cy = jj / (h - 1) * (gh - 1)

    def up(a):
        a = a.reshape(gh, gw, -1)
        return np.stack([ndimage.map_coordinates(a[..., k], [cy, cx], order=1, mode='nearest')
                         for k in range(a.shape[-1])], -1)
    out = dict(P=up(P), N=unit(up(N)), Pp=up(Pp), Np=unit(up(Np)))
    for k, v in info.items():
        if isinstance(v, np.ndarray) and v.shape == (len(P),):
            out[k] = up(v)[..., 0]
        elif np.ndim(v) == 0:
            out[k] = float(v)
    out['u'] = ii / (w - 1); out['v'] = jj / (h - 1)
    return out


# ---------------------------------------------------------------- the photo's view
class PhotoView:
    def __init__(self, PF, geoms):
        self.PF = PF
        self.VIEW = np.array([0, PF.CE, PF.SE])
        H, W = PF.PH * SS, PF.PW * SS
        zb = np.full((H, W), -1e9)
        for g in geoms:
            x, y, d = PF.project(g['Pp'].reshape(-1, 3))
            xi, yi = np.floor(x * SS).astype(int), np.floor(y * SS).astype(int)
            ok = (xi >= 0) & (xi < W) & (yi >= 0) & (yi < H)
            np.maximum.at(zb, (yi[ok], xi[ok]), d[ok])
        zb = np.where(zb < -1e8, ndimage.maximum_filter(zb, 3), zb)
        zp = np.where(zb < -1e8, np.nan, zb)
        sl = np.zeros_like(zb)
        for ax in (0, 1):
            for sh in (1, -1):
                sl = np.fmax(sl, np.nan_to_num(np.abs(np.roll(zp, sh, axis=ax) - zp), nan=0))
        self.zb, self.ztol = zb, .02 + np.minimum(1.2 * sl, .25)
        self.T4 = to_lin(PF.target4(SS))
        self.mask_dil = ndimage.binary_dilation(PF.MASK, iterations=1)
        cp = os.path.join(PF.HERE, 'reference', 'color_corr_rig.npy')
        self.corr = np.clip(np.load(cp), .6, 1.8) if os.path.exists(cp) and np.load(cp).shape == (H, W, 3) else np.ones((H, W, 3))

    def seen(self, Pp, Np):
        PF = self.PF
        x, y, d = PF.project(Pp)
        xi, yi = np.floor(x * SS).astype(int), np.floor(y * SS).astype(int)
        ok = (xi >= 0) & (xi < PF.PW * SS) & (yi >= 0) & (yi < PF.PH * SS)
        c = Np @ self.VIEW
        vis = np.zeros(len(Pp), bool)
        vis[ok] = (c[ok] > -.1) & (d[ok] >= self.zb[yi[ok], xi[ok]] - self.ztol[yi[ok], xi[ok]])
        vis &= self.mask_dil[np.clip(np.floor(y).astype(int), 0, PF.PH - 1), np.clip(np.floor(x).astype(int), 0, PF.PW - 1)]
        return vis, x, y, c

    def sample(self, img, x, y):
        return np.stack([ndimage.map_coordinates(img[..., k], [y * SS - .5, x * SS - .5], order=1, mode='nearest')
                         for k in range(img.shape[-1])], -1)


# the viewer's light on a surface facing N (model axes): key light, hemisphere, room environment
_KEY = unit(np.array([-.2, -.35, 1.0]))
_SKY, _GND = np.ones(3), srgb((232, 216, 200))
_ENV = np.array([.53, .57, .66])


def light(N):
    hemi = mix(np.broadcast_to(_GND, N.shape), np.broadcast_to(_SKY, N.shape), .5 + .5 * N[..., 2]) * 1.15
    return np.clip(N @ _KEY, 0, None)[..., None] + hemi + _ENV


# ---------------------------------------------------------------- pattern
def seen_as(c):
    """the albedo that shows as sRGB colour c on a surface facing the photo's camera"""
    return srgb(c) / light(np.array([0, math.cos(math.radians(12)), math.sin(math.radians(12))]))


SPOT = srgb((38, 26, 22))           # the leopard spots: near black, a touch of brown


def spot_field(P, seeds, rad, wob=.35, scale=1.0):
    """dark rosette-less leopard spots: distance to the nearest seed against its radius, with a
    wobbly edge; P and seeds in cm"""
    tree = cKDTree(seeds)
    d, i = tree.query(P, k=1)
    n = fbm(P * 9.0 * scale, 2) - .5
    r = rad[i] * (1 + wob * n * 2)
    return smooth(1.0, .78, d / r)



def worley(P, cell, seed):
    """distance from each point to the nearest of a jittered 3D lattice of points (cm), and that
    point's random value"""
    P = np.asarray(P, float) / cell
    c = np.floor(P).astype(np.int64)
    best = np.full(len(P), 9.0); val = np.zeros(len(P))
    for dx in (-1, 0, 1):
        for dy in (-1, 0, 1):
            for dz in (-1, 0, 1):
                q = c + (dx, dy, dz)
                h = (q[:, 0] * 73856093) ^ (q[:, 1] * 19349663) ^ (q[:, 2] * 83492791) ^ seed
                h = (h * 2654435761) & 0xffffffff
                j = np.stack([(h & 1023) / 1023, ((h >> 10) & 1023) / 1023, ((h >> 20) & 1023) / 1023], -1)
                d = np.linalg.norm(q + .15 + .7 * j - P, axis=1)
                m = d < best
                best[m] = d[m]; val[m] = ((h[m] >> 3) & 255) / 255
    return best * cell, val


def tail_line(PF):
    """the photo tail's middle line from the vent to the tip (photo pixels), and the s it starts at"""
    from skimage.morphology import skeletonize
    from scipy.sparse.csgraph import shortest_path
    from scipy.sparse import coo_matrix
    m = PF.MASK.copy(); m[:, :183] = False
    m = ndimage.binary_opening(m, iterations=1)
    lab, n = ndimage.label(m)
    m = lab == (np.argmax(ndimage.sum(m, lab, range(1, n + 1))) + 1)
    sk = skeletonize(m)
    ys, xs = np.nonzero(sk)
    idx = -np.ones(sk.shape, int); idx[ys, xs] = np.arange(len(xs))
    r, c, w = [], [], []
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            if dx == dy == 0:
                continue
            y2, x2 = ys + dy, xs + dx
            ok = (y2 >= 0) & (y2 < sk.shape[0]) & (x2 >= 0) & (x2 < sk.shape[1])
            j = np.where(ok, idx[np.clip(y2, 0, sk.shape[0] - 1), np.clip(x2, 0, sk.shape[1] - 1)], -1)
            k = ok & (j >= 0)
            r += list(np.arange(len(xs))[k]); c += list(j[k]); w += [math.hypot(dx, dy)] * int(k.sum())
    g = coo_matrix((w, (r, c)), shape=(len(xs), len(xs))).tocsr()
    start = int(np.argmin(xs + 0 * ys))
    d, pred = shortest_path(g, indices=start, return_predecessors=True)
    d[~np.isfinite(d)] = -1
    end = int(np.argmax(d))
    path = [end]
    while path[-1] != start:
        path.append(pred[path[-1]])
    pts = np.c_[xs[path[::-1]], ys[path[::-1]]].astype(float) + .5
    pts[:, 0] = ndimage.gaussian_filter1d(pts[:, 0], 2, mode='nearest')
    pts[:, 1] = ndimage.gaussian_filter1d(pts[:, 1], 2, mode='nearest')
    s0 = (pts[0, 0] - PF.XS) * PF.K
    return s0, pts


def partner(key):
    """the part on the other side and where a texel (u, v) of key is found on it"""
    if key == 'body':
        return 'body', lambda u, v: (u, 1 - v)
    if key[0] in ('limb', 'toe'):
        return (key[0], key[1], -key[2]) + tuple(key[3:]), lambda u, v: (u, np.mod(.5 - v, 1))
    if key[0] == 'eye':
        return ('eye', -key[1]), lambda u, v: (u, np.mod(.5 - v, 1))
    if key[0] == 'lid':
        return ('lid', -key[1]), lambda u, v: (np.mod(.5 - u, 1), v)


def sample_grid(img, u, v):
    h, w = img.shape[:2]
    out = [ndimage.map_coordinates(img[..., k], [v * (h - 1), u * (w - 1)], order=1, mode='nearest')
           for k in range(img.shape[-1])] if img.ndim == 3 else \
        [ndimage.map_coordinates(img, [v * (h - 1), u * (w - 1)], order=1, mode='nearest')]
    return np.stack(out, -1) if img.ndim == 3 else out[0]


def height_map(G, key, g):
    """skin relief in cm over one part: domed tubercles on the back, flanks, tail and tops of the
    legs; fine granules everywhere else"""
    P = g['P'].reshape(-1, 3)
    n = len(P)
    if key[0] in ('eye',):
        return np.zeros(g['u'].shape)
    d1, r1 = worley(P, .085, 11)                     # granules
    h = .006 * smooth(.034, .0, d1) * (.6 + .4 * r1)
    if key == 'body':
        s, sn = g['s'].ravel(), g['sn'].ravel()
        dors = smooth(-.45, .05, sn) * smooth(G.LEN, G.LEN - 3, s) * smooth(.8, 2.0, s)
        head = smooth(G.S_HEAD + .4, G.S_HEAD - .2, s)
        d2, r2 = worley(P, .22, 23)
        rad = .085 * (.75 + .5 * r2)
        tub = smooth(1, 0, d2 / rad) ** 1.5 * (.6 + .4 * r2)
        h = h + .03 * tub * dors * (1 - .7 * head) * (r2 > .25)
        # tail: soft rings between the fat segments
        tail = smooth(G._S_T0 - .2, G._S_T0 + .5, s)
        h = h + .012 * tail * np.cos(s / .19 * np.pi) ** 2
    elif key[0] == 'limb':
        d2, r2 = worley(P, .2, 31)
        tub = smooth(1, 0, d2 / (.07 * (.75 + .5 * r2))) ** 1.5
        h = h + .02 * tub * (r2 > .35)
    elif key[0] == 'toe':
        u = g['u'].ravel()
        h = .004 * smooth(.03, 0, d1) + .006 * np.cos(u * 40) ** 2 * (u < .8)     # little scale rings
    return h.reshape(g['u'].shape)


def normal_from_height(hgt, g):
    """tangent-space normal map from a height field (cm): along u is the texture's +x, along v its
    image rows"""
    P = g['P']
    du = np.linalg.norm(np.gradient(P, axis=1), axis=-1)
    dv = np.linalg.norm(np.gradient(P, axis=0), axis=-1)
    hx = np.gradient(hgt, axis=1) / np.maximum(du, 1e-5)
    hy = np.gradient(hgt, axis=0) / np.maximum(dv, 1e-5)
    n = unit(np.stack([-hx, hy, np.ones_like(hx)], -1))
    return n * .5 + .5


def eye_colour(g):
    """eyeball: grey-silver iris netted with dark veins, a vertical slit pupil, dark socket"""
    x, y, z = g['x'], g['y'], g['z']
    sa = math.sin(math.radians(62))
    rho = np.sqrt(x * x + y * y) / sa
    P = np.stack([x, y, z], -1).reshape(-1, 3)
    n1 = fbm(P * 6.0, 3).reshape(x.shape)
    n2 = fbm(P * 14.0 + 3, 2).reshape(x.shape)
    base = mix(seen_as((150, 145, 112)), seen_as((112, 106, 84)), smooth(.2, .9, rho)[..., None])
    vein = smooth(.07, .0, np.abs(n1 - .5)) * .8 + smooth(.05, 0, np.abs(n2 - .5)) * .5
    col = mix(base, seen_as((48, 40, 34)), np.clip(vein, 0, 1) * smooth(.15, .4, rho))
    col = mix(col, seen_as((40, 34, 30)), smooth(.8, .97, rho))            # dark rim
    half = .075 * np.sqrt(np.clip(1 - (y / (.82 * sa)) ** 2, 0, 1)) + .006
    pup = smooth(half * sa + .01, half * sa - .004, np.abs(x))
    col = mix(col, np.broadcast_to(srgb((6, 6, 7)), col.shape), pup)
    col = mix(col, np.broadcast_to(srgb((25, 20, 18)), col.shape), smooth(.44, .36, z))   # inside the socket
    return col


def bake(G):
    PF = G.PF
    rects = {}
    geoms = {}
    for sf in G.surfaces():
        r = G.atlas_rect(sf['key'])
        rects[sf['key']] = r
        geoms[sf['key']] = texel_geometry(G, sf, r, G.R_ph, G.T_ph, step=4 if r[2] >= 512 else 2)
        if sf['key'][0] == 'eye':
            e = [e for e in G.EYES if e.side == sf['key'][1]][0]
            P = geoms[sf['key']]['P']
            geoms[sf['key']]['N'] = unit(P - e.c)
            geoms[sf['key']]['Np'] = unit(G.skin_normals(geoms[sf['key']]['N'].reshape(-1, 3),
                                                         np.full((P[..., 0].size, 2), G.J_HEAD),
                                                         np.c_[np.ones(P[..., 0].size), np.zeros(P[..., 0].size)], G.R_ph)).reshape(P.shape)
    view = PhotoView(PF, list(geoms.values()))

    # ---- 1. the photo's colour where it sees the skin, as albedo
    own = {}
    share = np.zeros((PF.PH * SS, PF.PW * SS))
    for key, g in geoms.items():
        sh = g['u'].shape
        Pp, Np = g['Pp'].reshape(-1, 3), g['Np'].reshape(-1, 3)
        vis, x, y, c = view.seen(Pp, Np)
        w = vis * smooth(.42, .68, c)
        if key == 'body':      # the tail: only where the photo sees it nearly face on
            # and where the photo does not foreshorten it along its length (that smears the bands)
            Pg = g['Pp']
            d3 = np.linalg.norm(np.gradient(Pg, axis=1), axis=-1)
            xg, yg, _ = PF.project(Pg.reshape(-1, 3))
            d2 = np.hypot(np.gradient(xg.reshape(sh), axis=1), np.gradient(yg.reshape(sh), axis=1)) * PF.K
            along = (d2 / np.maximum(d3, 1e-9)).ravel()
            w = np.where(g['s'].ravel() > G._S_T0 + .8, vis * smooth(.25, .5, c) * smooth(.45, .75, along), w)
        if key[0] == 'eye':
            w = w * 0
        col = view.sample(view.T4 * view.corr, x, y)
        alb = np.clip(col / light(Np), 0, 1)
        own[key] = (alb.reshape(sh + (3,)), w.reshape(sh))
        xi, yi = np.floor(x * SS).astype(int), np.floor(y * SS).astype(int)
        ok = vis & (xi >= 0) & (xi < PF.PW * SS) & (yi >= 0) & (yi < PF.PH * SS)
        np.maximum.at(share, (yi[ok], xi[ok]), w[ok])

    # ---- 2. the far side from the near side's mirror point, then fill what neither sees
    alb_parts = {}
    for key, g in geoms.items():
        a, w = own[key]
        pk, mp = partner(key)
        pa, pw = own[pk]
        uu, vv = mp(g['u'], g['v'])
        ma, mw = sample_grid(pa, uu, vv), sample_grid(pw, uu, vv)
        W = w + (1 - w) * mw
        A = (a * w[..., None] + ma * ((1 - w) * mw)[..., None]) / np.maximum(W, 1e-6)[..., None]
        alb_parts[key] = (A, W)

    out = {}
    rng = np.random.default_rng(3)
    for key, g in geoms.items():
        A, W = alb_parts[key]
        lum = A.mean(-1)
        loc = ndimage.median_filter(lum, size=15)
        notspot = smooth(.45, .75, lum / np.maximum(loc, 1e-4))
        fill = push_pull(A, np.clip(W * 1.6, 0, 1) * (.05 + .95 * notspot))
        if key == 'body':
            s, sn = g['s'], g['sn']
            # the back and the top of the head take the ground colour the photo shows on the flank
            # just below them (between the spots), column by column
            gw = W * notspot * (W > .6) * smooth(-.3, .1, sn) * (A.mean(-1) > .05)
            ref = (A * gw[..., None]).sum(0) / np.maximum(gw.sum(0), 1e-6)[:, None]
            have = gw.sum(0) > 3
            cols = np.arange(A.shape[1])
            ref = np.stack([np.interp(cols, cols[have], ref[have, k]) for k in range(3)], -1)
            ref = ndimage.gaussian_filter1d(ndimage.median_filter(ref, size=(61, 1), mode='nearest'), 25, axis=0, mode='nearest')
            top = smooth(-.1, .35, sn) * (1 - np.clip(W * 1.6, 0, 1))
            fill = mix(fill, np.broadcast_to(ref[None], fill.shape), top)
            # the snout tip: the photo sees it edge on
            W = W * smooth(.25, .6, s)
            # the tail's bands go right round it: read them off the photo along the middle line of
            # its tail, base to tip, one colour per ring
            sc = s[0]
            s0, pts = tail_line(PF)
            # each ring of the posed tail goes to the nearest point of the photo's tail line,
            # in order from base to tip
            seg = np.r_[0, np.cumsum(np.linalg.norm(np.diff(pts, axis=0), axis=1))]
            xr, yr, _ = PF.project(g['Pp'].reshape(-1, 3))
            rc = np.c_[xr.reshape(s.shape).mean(0), yr.reshape(s.shape).mean(0)]
            dense = np.linspace(0, seg[-1], 2000)
            line = np.c_[np.interp(dense, seg, pts[:, 0]), np.interp(dense, seg, pts[:, 1])]
            _, near = cKDTree(line).query(rc)
            a = np.maximum.accumulate(dense[near])
            a = np.where(sc < s0, 0, a)
            x = np.interp(a, seg, pts[:, 0]); y = np.interp(a, seg, pts[:, 1])
            tx, ty = np.gradient(np.interp(a + 1, seg, pts[:, 0]) - x), np.gradient(np.interp(a + 1, seg, pts[:, 1]) - y)
            dx_ = -(np.interp(a + 1, seg, pts[:, 1]) - y); dy_ = np.interp(a + 1, seg, pts[:, 0]) - x     # across the tail
            acc = 0
            for o in (-.4, 0, .4):
                acc = acc + view.sample(view.T4, x + o * dx_, y + o * dy_)
            prof = acc / 3 / light(np.array([0, PF.CE, PF.SE]))[None]
            prof = ndimage.gaussian_filter1d(np.clip(prof, 0, 1), .6, axis=0)
            dark = np.nonzero((prof.mean(-1) < .03) & (sc > s0))[0]
            s_band = sc[dark[0]] if len(dark) else G._S_T0 + 1.5
            tail = smooth(s_band - .45, s_band - .1, s)
            under = smooth(-.55, -.9, sn)
            ring = mix(np.broadcast_to(prof[None], fill.shape), np.broadcast_to(seen_as((214, 206, 200)), fill.shape), under * .35)
            fill = mix(fill, ring, tail)
            W = W * (1 - .0 * tail)
            # leopard spots on the back and head the photo does not show, the photo's size and spacing
            zone = (s < G._S_T0 + 1.0) & (s > .25) & (sn > -.4)
            P = g['P']
            cand = P[zone][rng.permutation(zone.sum())[:20000]]
            sk = np.interp(-cand[:, 0], [0, G.S_HEAD, G.S_HEAD + 1.5, 20], [.55, .55, 1, 1])
            seeds, rads = [], []
            tree_pts = np.zeros((0, 3))
            for p, k in zip(cand, sk):
                md = .5 * k
                if len(seeds) and np.min(np.sum((np.array(seeds[-400:]) - p) ** 2, 1)) < md * md:
                    continue
                if len(seeds) > 400 and np.min(np.sum((np.array(seeds) - p) ** 2, 1)) < md * md:
                    continue
                seeds.append(p); rads.append(k * rng.uniform(.15, .25))
            seeds, rads = np.array(seeds), np.array(rads)
            sp = spot_field(P.reshape(-1, 3), seeds, rads).reshape(s.shape)
            sp = sp * zone * smooth(.7, .2, W) * smooth(-.4, -.15, sn)
            fill = mix(fill, np.broadcast_to(SPOT, fill.shape), sp)
            # the belly: pale cream, a touch warmer toward the throat
            belly = smooth(-.55, -.85, sn) * smooth(.4, .05, W) * smooth(G._S_T0 + 1.5, G._S_T0 + .5, s)
            fill = mix(fill, np.broadcast_to(seen_as((236, 226, 214)), fill.shape), belly * .6)
        elif key[0] == 'toe':
            W = W * 0
            fill = mix(np.broadcast_to(seen_as((196, 166, 150)), fill.shape), np.broadcast_to(seen_as((215, 150, 80)), fill.shape), smooth(.25, 0, g['u']) * .6)
            cu = g['claw_u']
            claw = smooth(cu - .02, cu + .04, g['u'])
            fill = mix(fill, np.broadcast_to(seen_as((120, 108, 98)), fill.shape), claw * .85)
        elif key[0] == 'eye':
            fill = eye_colour(g)
        Wc = np.clip(W * 1.6, 0, 1)
        col = A * Wc[..., None] + fill * (1 - Wc[..., None]) if key[0] != 'eye' else fill
        if key[0] == 'toe':
            col = mix(col, np.broadcast_to(seen_as((120, 108, 98)), col.shape), smooth(g['claw_u'] + .02, g['claw_u'] + .06, g['u']) * .8)
        hgt = height_map(G, key, g)
        nrm = normal_from_height(hgt, g)
        rough = np.full(g['u'].shape, .62) - 4 * hgt
        if key[0] == 'eye':
            rough[:] = .08
        if key[0] == 'toe':
            rough = mix(rough[..., None], np.full(rough.shape + (1,), .35), smooth(g['claw_u'], g['claw_u'] + .05, g['u'])[..., None])[..., 0]
        out[key] = (col, nrm, rough, W)
    return out, rects, share


def atlas(out, rects, W, H):
    alb = np.zeros((H, W, 3)); nrm = np.zeros((H, W, 3)); mr = np.zeros((H, W, 3))
    used = np.zeros((H, W), bool)
    for key, (col, n, r, _) in out.items():
        x0, y0, w, h = rects[key]
        alb[y0:y0 + h, x0:x0 + w] = to_srgb(col)
        nrm[y0:y0 + h, x0:x0 + w] = n
        mr[y0:y0 + h, x0:x0 + w, 1] = np.clip(r, .05, 1)
        mr[y0:y0 + h, x0:x0 + w, 0] = 1
        used[y0:y0 + h, x0:x0 + w] = True
    idx = ndimage.distance_transform_edt(~used, return_distances=False, return_indices=True)
    for a in (alb, nrm, mr):
        a[:] = a[idx[0], idx[1]]
    return alb, nrm, mr
