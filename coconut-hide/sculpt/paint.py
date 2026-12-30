"""Colour and fine relief of the shell, computed for any points on it (so there are no texture seams)."""
import numpy as np
from scipy.spatial import cKDTree
import shape as S
from shape import noise, sstep

def hexc(h): return (np.array([int(h[i:i + 2], 16) for i in (0, 2, 4)]) / 255.) ** 2.2
def mix(a, b, t): t = np.clip(t, 0, 1)[:, None]; return a * (1 - t) + b * t
def fbm(P, s, seed, n=4, p=.55): return sum(noise(P, s / 2.1 ** k, seed + k) * p ** k for k in range(n)) / np.sqrt(sum(p ** (2 * k) for k in range(n)))
rng = np.random.default_rng(5)

def dirv(t, a): return np.stack([np.sin(t) * np.cos(a), np.sin(t) * np.sin(a), np.cos(t)], -1)
def strokes(n, L, W, th=None, az=None, slant=.35, seed=0, along=None):
    """n spindle marks lying on the shell, roughly along the meridians: centre, direction, half-length, half-width, strength"""
    g = np.random.default_rng(seed); t = np.arccos(g.uniform(-.52, 1, n)) if th is None else th; a = g.uniform(-np.pi, np.pi, n) if az is None else az
    d = dirv(t, a); c = S.C + d * S.RP(t)[:, None]; e = np.stack([np.cos(t) * np.cos(a), np.cos(t) * np.sin(a), -np.sin(t)], -1); f = np.cross(d, e)
    b = (.9 * noise(c, 5., 21) * slant + g.normal(0, slant, n)); u = e * np.cos(b)[:, None] + f * np.sin(b)[:, None]
    return dict(c=c, u=u, v=np.cross(d, u), L=np.exp(g.uniform(*np.log(L), n)), W=np.exp(g.uniform(*np.log(W), n)), s=g.uniform(.45, 1, n), bend=g.normal(0, .22, n))
def near(P, K, k=6):
    """coverage of each point by the marks K: (value 1 on the axis .. 0 on the edge .. negative outside, strength)"""
    T = cKDTree(K['c']); d, i = T.query(P, k=k, distance_upper_bound=K['L'].max() * 1.6); best = np.full(len(P), -9.); st = np.zeros(len(P))
    for j in range(k):
        m = np.nonzero(i[:, j] < len(K['c']))[0]; q = i[m, j]; w = P[m] - K['c'][q]; x = (w * K['u'][q]).sum(1) / K['L'][q]; y = ((w * K['v'][q]).sum(1) - K['bend'][q] * K['L'][q] * x ** 2 * .35) / K['W'][q]
        e = 1 - np.sqrt(x ** 2 + y ** 2); b = e > best[m]; best[m[b]] = e[b]; st[m[b]] = K['s'][q[b]]
    return best, st

FLECK = strokes(6500, (.018, .085), (.010, .030), slant=.6, seed=1)
DASH = strokes(800, (.07, .22), (.014, .050), slant=.45, seed=2)
_t = np.r_[rng.uniform(.55, 1.9, 34), rng.uniform(.7, 1.7, 12)]; _a = np.r_[rng.uniform(-np.pi, np.pi, 34), S.SEAM[0] + rng.normal(0, .022, 12)]
FIBRE = strokes(46, (.22, .80), (.014, .034), th=_t, az=_a, slant=.20, seed=3)
_n = FIBRE['c'][34:] - S.C; _n /= np.linalg.norm(_n, axis=1)[:, None]; _z = np.array([0, 0, -1.]) + _n * _n[:, 2:]; _z += rng.normal(0, .05, _z.shape); FIBRE['u'][34:] = _z / np.linalg.norm(_z, axis=1)[:, None]; FIBRE['v'][34:] = np.cross(_n, FIBRE['u'][34:]); FIBRE['bend'][34:] *= .3      # those beside the open seam run with it
_t = np.r_[rng.uniform(.12, 1.65, 62), rng.uniform(.1, 1.0, 34)]; _a = np.r_[S.SEAM[1] + rng.normal(0, .26, 62) / np.sin(_t[:62]) / 6, S.SEAM[2] + rng.normal(0, .28, 34) / np.sin(_t[62:]) / 6]
PORE = strokes(96, (.045, .14), (.022, .055), th=_t, az=_a, slant=.25, seed=4)
SPOT = strokes(9, (.18, .40), (.10, .20), seed=8)

def paint(P):
    q, R, th, az = S.polar(P); N = len(P)
    g = noise(P, .07, 11); g2 = noise(P, .20, 12); up = sstep(2.0, .6, th)
    # --- outside
    zz = P[:, 2] + .30 * P[:, 0] * np.sin(P[:, 1] * .3) + .12 * noise(P, 1.8, 13); line = noise(np.c_[P[:, 0] * .55, P[:, 1] * .55, zz * 22], .8, 14) * np.clip(.6 + .5 * noise(P, 1.5, 26), 0, 1.5)      # sanding marks
    f0 = fbm(P, 3.2, 30); c = mix(hexc('5d4427'), hexc('3a2612'), .60 + .46 * f0 + .10 * line + .16 * fbm(P, .5, 33, 3)); c = mix(c, hexc('75593a'), .30 + .30 * fbm(P, 1.7, 40))
    c = c * (1 + .07 * line + .12 * g + .08 * g2)[:, None]; H = .0012 * line + .0014 * g
    reg = fbm(P, 3.4, 50, 2); pv = .80 * fbm(P * [1, 1, .75], .85, 60, 5, .72) + .40 * reg + .16 * up; pa = sstep(.72, .98, pv) * np.clip(.72 + .30 * g + .30 * g2, 0, 1); pa = np.maximum(pa, .75 * sstep(1.25, 1.6, fbm(P, .22, 66, 3, .7) + .35 * reg))      # patches where the husk's pale skin is left
    tan = mix(hexc('7d5c36'), hexc('b3946a'), .42 + .30 * g2 + .25 * g); c = mix(c, tan, pa * .88); H += .0065 * pa
    c = mix(c, hexc('5a2d14'), .55 * sstep(.95, 1.5, fbm(P, .8, 70, 4)) * sstep(.2, .6, pv))                       # rusty spots
    for K, w, h in ((FLECK, .75, .002), (DASH, .85, .004)):
        e, s = near(P, K); e = e + .30 * g2 + .18 * g; k = sstep(0, .35, e) * s; c = mix(c, hexc('5a3f22') * .55, sstep(-.8, -.1, e) * s * .35 * (e < .1)); c = mix(c, hexc('b2946a'), k * w); H += h * k
    e, s = near(P, FIBRE); s = .55 + .45 * s; c = mix(c, hexc('2a190b'), sstep(-1.1, -.15, e) * .75 * s); k = sstep(0, .45, e + .12 * g2); c = mix(c, hexc('c2a679'), k * .92 * s); H += .012 * k - .012 * sstep(-1.1, -.2, e) * (e < 0)
    # the seam that has cracked open, and the row of pores along the next
    w = np.sin(th) * R * S.wrap(az - S.SEAM[0] - .018 * noise(P, 1.3, 15)) + .02 * noise(P, .35, 16); on = sstep(.42, .60, th) * sstep(1.95, 1.6, th)
    c = mix(c, tan * .9, .55 * np.exp(-(w / .22) ** 2) * on * np.clip(.6 + .5 * g2, 0, 1)); wd = .030 * np.clip(1 + .7 * noise(P, .9, 17), .15, 2); cr = sstep(1.5, .6, np.abs(w) / wd) * on; c = mix(c, hexc('150b05'), cr * .93); H += -.055 * cr + .010 * np.exp(-((np.abs(w) - .09) / .05) ** 2) * on
    e, s = near(P, PORE); e = e + .2 * g2; rim = sstep(-.75, -.25, e); c = mix(c, hexc('a3835a'), rim * .55 * s); k = sstep(-.15, .15, e); c = mix(c, hexc('1b0f06'), k * .92); H += -.050 * k + .008 * rim * (e < 0)
    for i, (a, t, rad, dep) in enumerate(S.EYE):                                                                  # eyes: a ragged pale halo, dark and rough inside
        p, n = S.eye_pos(i); v = P - p; h = v @ n; s = np.linalg.norm(v - h[:, None] * n, axis=1) / rad * (1 + .10 * noise(P, .7, 18)); front = h > -1
        halo = sstep(.25, .75, sstep(2.1, 1.0, s) * 1.15 + .38 * fbm(P, .6, 80, 5, .75) - .28) * front; c = mix(c, tan, halo * .60); ins = sstep(1.0, .82, s + .07 * fbm(P, .4, 83, 3)) * front
        c = mix(c, mix(hexc('3b2713'), hexc('140b05'), .55 + .5 * fbm(P, .35, 85, 3)), ins * .92); H += ins * .012 * fbm(P, .22, 88, 2)
    # --- inside: dark, matted, a few pale scabs
    b = mix(hexc('3d2a17'), hexc('1c1007'), .48 + .42 * fbm(P, 2.6, 31)); b = mix(b, hexc('4b3720'), .60 * sstep(.35, 1.5, fbm(P, 1.4, 41)))
    m1 = noise(np.c_[P[:, 0] * 1.0, P[:, 1] * 6, P[:, 2] * 2], .5, 19); b = b * (1 + .16 * g + .13 * m1 + .10 * g2)[:, None]; Hi = .004 * g + .004 * m1 + .003 * g2
    ci = S.C + (SPOT['c'] - S.C) * .935; e, s = near(P, dict(SPOT, c=ci), 3); k = sstep(0, .4, e + .35 * g2 + .2 * g); b = mix(b, hexc('a08258'), k * .8 * s); Hi += .012 * k
    vein = np.abs(noise(P, 2.0, 22) + .25 * noise(P, .5, 23)); b = mix(b, hexc('8a6d47'), .45 * sstep(.035, .012, vein) * sstep(.7, 1.3, noise(P, 2.4, 24)))
    p, n = S.eye_pos(0); v = P - p; s = np.linalg.norm(v - (v @ n)[:, None] * n, axis=1) + .16 * fbm(P, .9, 90, 3); b = mix(b, hexc('94713f') * (1 + .2 * g[:, None]), sstep(1.02, .72, s) * .85 * (v @ n > -1.2))
    # --- the sawn edges
    d_o, d_i = np.abs(S.outer(P)), np.abs(S.inner(P)); fl = noise(np.c_[P[:, 0] * 5, P[:, 1] * 5, P[:, 2] * 5], .5, 25)
    r = mix(hexc('7c6240'), hexc('46301a'), .50 + .28 * fl + .25 * fbm(P, .5, 95, 3)); r = r * (1 + .12 * g)[:, None]; Hc = .004 * fl + .003 * g
    inside = d_i < d_o; cut = sstep(.022, .055, np.minimum(d_o, d_i) + .006 * g2)
    col = np.where(inside[:, None], b, c); H = np.where(inside, Hi, H); worn = sstep(.11, .02, np.abs(S.door(P))) + sstep(.09, .02, P[:, 2])
    col = mix(col, hexc('96764a'), np.clip(worn, 0, 1) * .30 * (1 - cut)); col = col * (1 - cut)[:, None] + r * cut[:, None]; H = H * (1 - cut) + Hc * cut
    return np.clip(col, 0, 1).astype('f4'), H.astype('f4')
