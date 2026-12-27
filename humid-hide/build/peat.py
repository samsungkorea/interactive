"""Moist coco peat for the tub: one crumbly body, loose crumbs and coir fibres on top. mm, floor of the tub at z=0."""
import math
import numpy as np
from PIL import Image, ImageDraw
from scipy.ndimage import gaussian_filter
from scipy.spatial import Delaunay
TILE = 48.                                     # mm covered by one texture tile

def textures(folder, n=1024, seed=5):
    """grains and fibres laid over one another; the same strokes give the colour and the relief"""
    g = np.random.default_rng(seed); s = n / TILE; col = Image.new('RGB', (n, n), (26, 15, 9)); hgt = Image.new('L', (n, n), 20); dc, dh = ImageDraw.Draw(col), ImageDraw.Draw(hgt)
    def lay(P, c, h, w=0):
        lo, hi = P.min(0), P.max(0)
        for ox in (-n, 0, n):
            for oy in (-n, 0, n):
                if hi[0] + ox < -4 or lo[0] + ox > n + 4 or hi[1] + oy < -4 or lo[1] + oy > n + 4: continue
                q = [(x + ox, y + oy) for x, y in P]
                if w: dc.line(q, c, w, 'curve'); dh.line(q, h, w, 'curve')
                else: dc.polygon(q, c); dh.polygon(q, h)
    N = 26000
    for i in range(N):
        t = i / N; r = s * .5 * min(1.5, .2 + g.exponential(.2)) * (1.25 - .45 * t); k = g.integers(5, 9); a = np.sort(g.uniform(0, 2 * math.pi, k)); e = g.uniform(.45, 1); u = g.uniform(0, math.pi); rr = r * g.uniform(.7, 1.2, k)
        x, y = rr * np.cos(a), rr * np.sin(a) * e; P = np.c_[x * math.cos(u) - y * math.sin(u), x * math.sin(u) + y * math.cos(u)] + g.uniform(0, n, 2)
        b = (.5 + .5 * t) * g.uniform(.6, 1.25); c = np.array([84, 54, 35]) * b + g.normal(0, 3, 3)
        if g.random() < .03: c = np.array([112, 78, 51]) * g.uniform(.8, 1.1)
        lay(P, tuple(int(v) for v in np.clip(c, 0, 255)), int(np.clip(60 + 130 * t + g.uniform(-35, 45), 0, 255)))
        if i % 170 == 0:
            m = g.integers(5, 10); d = np.cumsum(g.normal(0, .3, m)) + g.uniform(0, 2 * math.pi); L = s * g.uniform(2, 9) / m; F = np.cumsum(np.c_[np.cos(d), np.sin(d)] * L, 0) + g.uniform(0, n, 2)
            lay(F, tuple(int(v) for v in np.array([112, 77, 50]) * g.uniform(.6, 1.05)), int(150 + 90 * t), int(g.integers(2, 4)))
    H = np.asarray(hgt, 'f4') / 255; H = .65 * gaussian_filter(H, 1.1, mode='wrap') + .35 * gaussian_filter(H, 3.5, mode='wrap')
    dx = (np.roll(H, -1, 1) - np.roll(H, 1, 1)) * 5; dy = (np.roll(H, -1, 0) - np.roll(H, 1, 0)) * 5; nrm = np.dstack([-dx, dy, np.ones_like(H)]); nrm /= np.linalg.norm(nrm, axis=2, keepdims=True)
    C = np.asarray(col, 'f4'); C = gaussian_filter(C, (.6, .6, 0), mode='wrap') * (.62 + .6 * H)[..., None]
    a, b = folder + '/peat.jpg', folder + '/peat_normal.jpg'; Image.fromarray(np.clip(C, 0, 255).astype('u1')).save(a, quality=88); Image.fromarray(((nrm * .5 + .5) * 255).astype('u1')).save(b, quality=88); return a, b

def waves(seed, m, lo, hi):
    g = np.random.default_rng(seed); K = [(2 * math.pi / g.uniform(lo, hi), g.uniform(0, 2 * math.pi), g.uniform(0, 2 * math.pi)) for _ in range(m)]
    return lambda x, y: sum(np.sin(k * (x * math.cos(d) + y * math.sin(d)) + p) for k, d, p in K) / math.sqrt(m / 2)
big, small, crumb = waves(1, 7, 45, 110), waves(2, 14, 7, 17), waves(3, 24, 2.6, 5)

def build(outline, wall, level, seed=9):
    """outline(inset) -> loop of xy; wall(z) -> inset of the tub's inner face. Gives (verts, faces, loop uvs) for body, crumbs, fibres"""
    g = np.random.default_rng(seed); top = lambda x, y: level + 1.5 * big(x, y) + .5 * small(x, y) + .22 * crumb(x, y)
    def loop(d):
        P = np.array(outline(d)); Q = []
        for p, q in zip(P, np.roll(P, -1, 0)): k = 5 if i_long(p, q) else 1; Q += [p + (q - p) * t / k for t in range(k)]
        return np.array(Q)
    i_long = lambda p, q: np.hypot(*(q - p)) > 4
    base = loop(wall(level)); m = len(base)
    # rows up the side, following the wall; the surface meets the wall where it happens to be high or low
    rim = top(*base.T); lows = [.35, .7, 1.4, 2.6, 4.2, 6]; ts = np.linspace(0, 1, 12)[1:]; V = []
    for z in lows: V.append(np.c_[loop(wall(z) + .3), np.full(m, z)])
    for t in ts:
        z = 6 + (rim - 6) * t; P = np.array([loop(d)[j] for j, d in enumerate(wall(z) + .3)]) if t == 1 else None
        if P is None: a, b = loop(wall(z.min()) + .3), loop(wall(z.max()) + .3); f = ((z - z.min()) / max(np.ptp(z), 1e-6))[:, None]; P = a + (b - a) * f
        V.append(np.c_[P, z])
    R = len(V); edge = loop(wall(level) + .3);      # the skin is meshed on this clean outline, then takes the wall's real points
    real = V[-1][:, :2]; F, U = [], []; seg = np.hypot(*(np.roll(base, -1, 0) - base).T); arc = np.r_[0, np.cumsum(seg)]; arc *= round(arc[-1] / TILE) / arc[-1]
    for r in range(R - 1):
        for j in range(m): k = (j + 1) % m; F.append((r * m + j, r * m + k, (r + 1) * m + k, (r + 1) * m + j)); U += [(arc[j], V[r][j, 2] / TILE), (arc[j + 1], V[r][k, 2] / TILE), (arc[j + 1], V[r + 1][k, 2] / TILE), (arc[j], V[r + 1][j, 2] / TILE)]
    V = np.concatenate(V); F.append(tuple(range(m))[::-1]); U += [tuple(V[j, :2] / TILE) for j in F[-1]]
    # top skin
    hx, hy = edge.max(0); s = 1.55; gx, gy = np.meshgrid(np.arange(-hx, hx, s), np.arange(-hy, hy, s * .87)); gx[1::2] += s / 2; I = np.c_[gx.ravel(), gy.ravel()]; I += g.uniform(-.38, .38, I.shape)
    e1 = np.roll(edge, -1, 0) - edge; ln = np.hypot(*e1.T); keep = ln > 1e-6; nx = np.c_[-e1[:, 1], e1[:, 0]][keep] / ln[keep, None]
    depth = lambda P: np.min((P @ nx.T) - np.sum(edge[keep] * nx, 1), 1)         # how far inside the wall
    I = I[depth(I) > .9]; T = Delaunay(np.r_[edge, I]).simplices; o = (R - 1) * m; ids = np.r_[np.arange(o, o + m), np.arange(len(V), len(V) + len(I))]
    V = np.r_[V, np.c_[I, top(*I.T) + g.uniform(-.28, .32, len(I))]]
    A = np.r_[edge, I]; ok = ~(T < m).all(1); q = A[T]; flat = np.abs((q[:, 1, 0] - q[:, 0, 0]) * (q[:, 2, 1] - q[:, 0, 1]) - (q[:, 1, 1] - q[:, 0, 1]) * (q[:, 2, 0] - q[:, 0, 0])) < .02; T = T[ok | ~flat]; q = A[T]; d1, d2 = q[:, 1] - q[:, 0], q[:, 2] - q[:, 0]; c = d1[:, 0] * d2[:, 1] - d1[:, 1] * d2[:, 0]; T = T[np.abs(c) > 1e-7]; c = c[np.abs(c) > 1e-7]; T[c < 0] = T[c < 0][:, ::-1]
    A[:m] = real; F += [tuple(int(i) for i in ids[t]) for t in T]; U += [tuple(p) for t in T for p in A[t] / TILE]
    body = (V, F, U)
    # loose crumbs, half sunk
    phi = (1 + 5 ** .5) / 2; ico = np.array([(-1, phi, 0), (1, phi, 0), (-1, -phi, 0), (1, -phi, 0), (0, -1, phi), (0, 1, phi), (0, -1, -phi), (0, 1, -phi), (phi, 0, -1), (phi, 0, 1), (-phi, 0, -1), (-phi, 0, 1)]) / 1.902
    IF = np.array([(0, 11, 5), (0, 5, 1), (0, 1, 7), (0, 7, 10), (0, 10, 11), (1, 5, 9), (5, 11, 4), (11, 10, 2), (10, 7, 6), (7, 1, 8), (3, 9, 4), (3, 4, 2), (3, 2, 6), (3, 6, 8), (3, 8, 9), (4, 9, 5), (2, 4, 11), (6, 2, 10), (8, 6, 7), (9, 8, 1)])
    def spots(n, margin): P = np.c_[g.uniform(-hx, hx, n * 2), g.uniform(-hy, hy, n * 2)]; return P[depth(P) > margin][:n]
    cv, cf, cu = [], [], []
    for x, y in spots(4200, 1.9):
        r = min(1.55, .32 + g.exponential(.3)); q = ico * g.uniform(.65, 1.25, (12, 1)) * r * np.array([g.uniform(.7, 1.3), g.uniform(.7, 1.2), g.uniform(.5, .85)]); a = g.uniform(0, 6.28); q = q @ np.array([[math.cos(a), math.sin(a), 0], [-math.sin(a), math.cos(a), 0], [0, 0, 1]])
        b = len(cv) * 12; cv.append(q + [x, y, top(x, y) + r * .22]); cf += [tuple(int(i) for i in t + b) for t in IF]; w = g.uniform(0, 1, 2); cu += [tuple(w + q[i, :2] / TILE + q[i, 2] / TILE * .6) for t in IF for i in t]
    # coir: thin bent hairs lying on the surface, a few ends lifting
    fv, ff, fu = [], [], []; n = 0
    for x, y in spots(170, 9):
        L = g.uniform(3, 13); k = 8; d = g.uniform(0, 6.28) + np.cumsum(g.normal(0, .28, k)); P = np.array([x, y]) + np.cumsum(np.c_[np.cos(d), np.sin(d)] * L / k, 0)
        if depth(P).min() < .8: continue
        rad = g.uniform(.06, .13); lift = g.uniform(0, 1.6) if g.random() < .3 else 0; z = top(*P.T) + .32 + lift * np.linspace(0, 1, k) ** 2; C = np.c_[P, z]; D = np.gradient(C, axis=0); D /= np.linalg.norm(D, axis=1, keepdims=True); S = np.cross(D, [0, 0, 1]); S /= np.linalg.norm(S, axis=1, keepdims=True); W = np.cross(S, D); tp = rad * np.r_[np.ones(k - 2), .7, .25][:, None]
        for a in (0, 2.094, 4.189): fv.append(C + tp * (S * math.cos(a) + W * math.sin(a)))
        for a in range(3):
            for i in range(k - 1): b = (a + 1) % 3; ff.append((n + a * k + i, n + a * k + i + 1, n + b * k + i + 1, n + b * k + i))
        ff += [(n, n + k, n + 2 * k), (n + 3 * k - 1, n + 2 * k - 1, n + k - 1)]; n += 3 * k
    return body, (np.concatenate(cv), cf, cu), (np.concatenate(fv), ff, None)
