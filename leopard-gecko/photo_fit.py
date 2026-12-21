"""Camera and measurements of reference/side_photo.jpg, the side view the model is fitted to.

The photo is treated as an orthographic view from the gecko's right (+Y in model space),
tilted down by E. Model space: cm, snout tip at X=0, body along -X, Z up.
"""
import json, math, os
import numpy as np
from PIL import Image
from scipy import ndimage
from scipy.interpolate import PchipInterpolator

HERE = os.path.dirname(os.path.abspath(__file__))
REF = os.path.join(HERE, 'reference')
PHOTO = np.asarray(Image.open(os.path.join(REF, 'side_photo.jpg')).convert('RGB')).astype(float) / 255
MASK = np.asarray(Image.open(os.path.join(REF, 'side_mask.png'))) > 127
PH, PW = MASK.shape
cols = np.nonzero(MASK.any(0))[0]
XS = int(cols.min())                # snout tip column
VENT_X = 180                        # column of the vent, behind the hind leg
SVL = 12.6                          # snout-vent length, cm
K = SVL / (VENT_X - XS)             # cm per photo pixel
E = math.radians(12)                # camera looks down this much
CE, SE = math.cos(E), math.sin(E)
YG = 88.7                           # photo row of model Z=0 at Y=0
X_TB = 198                          # last column used for the outline (tail turns toward camera after it)
S_TB = (X_TB - XS) * K


def project(P):
    P = np.asarray(P, float)
    x = XS - P[..., 0] / K
    y = YG - (P[..., 2] * CE - P[..., 1] * SE) / K
    depth = P[..., 1] * CE + P[..., 2] * SE
    return x, y, depth


def unproject(x, y, Y):
    """photo pixel + known lateral offset Y -> model point"""
    return np.array([-(x - XS) * K, Y, ((YG - y) * K + Y * SE) / CE])


def outline():
    """photo top / bottom edge rows per column (float, bottom = row below the last mask pixel).
    Bottom is only measured where nothing hangs below the body: chin, belly between the legs,
    tail base; elsewhere it is interpolated."""
    xs, top, bot = [], [], []
    for x in range(XS, X_TB + 1):
        ys = np.nonzero(MASK[:, x])[0]
        if len(ys) == 0:
            continue
        t = ys[0]
        b = t
        while b + 1 < PH and MASK[b + 1, x]:
            b += 1
        xs.append(x); top.append(t); bot.append(b + 1)
    xs, top, bot = np.array(xs, float), np.array(top, float), np.array(bot, float)
    ok = ((xs <= 70) | ((xs >= 108) & (xs <= 160)) | (xs >= 182))
    # throat and chest, read by eye where the far front leg hangs below them (same line as the mask's trace)
    ax, ay = np.array([72, 80, 88, 96, 104.]), np.array([49, 53, 58, 64, 69.]) + 1
    kx = np.concatenate([xs[ok], ax]); ky = np.concatenate([bot[ok], ay])
    o = np.argsort(kx)
    bi = PchipInterpolator(kx[o], ky[o])(xs)
    return xs, top, bi


def spots():
    """dark blobs on the body in the photo: (x, y, r_px)"""
    lum = PHOTO.mean(-1)
    # darker than the skin around it: local contrast against a wide median of the gecko's own pixels
    ref = ndimage.median_filter(np.where(MASK, lum, np.nan), size=9, mode='nearest')
    ref = np.where(np.isnan(ref), lum, ref)
    dark = MASK & (lum < .5) & (lum < ref * .72)
    yy, xx = np.mgrid[0:PH, 0:PW]
    dark &= xx < X_TB - 2
    dark &= ~(((xx - 52) ** 2 + (yy - 29) ** 2) < 7.5 ** 2)          # the eye
    er = ndimage.binary_erosion(MASK, iterations=2)
    dark &= er                                                        # not the outline shading
    lab, n = ndimage.label(dark, structure=np.ones((3, 3)))
    out = []
    for i in range(1, n + 1):
        m = lab == i
        a = m.sum()
        if a < 2:
            continue
        ys, xs_ = np.nonzero(m)
        ext = max(np.ptp(ys), np.ptp(xs_)) + 1
        if ext > 2.6 * math.sqrt(a) + 1:
            dark[m] = False          # a thin line: a skin fold's shadow, not a spot
            continue
        cy, cx = ndimage.center_of_mass(m)
        out.append((cx + .5, cy + .5, math.sqrt(a / math.pi) + .2))
    return np.array(out), dark


def save_camera(offset, out):
    """camera for the comparison render, in glTF space after the build's centring.
    model (X,Y,Z) -> glTF (X, Z, -Y), then minus offset (already in metres)."""
    json.dump({'XS': XS, 'K': K, 'E': E, 'YG': YG, 'PW': PW, 'PH': PH, 'offset': list(map(float, offset))},
              open(out, 'w'))


def target4(S=4, rounds=6):
    """the photo at S times its resolution, gecko colours carried past the outline (no sky in them:
    the photo's own blur tints the outermost two pixels with the background), built so that averaging
    each SxS block gives back the photo's pixel exactly (back-projection)"""
    inner = ndimage.binary_erosion(MASK, iterations=2)
    idx = ndimage.distance_transform_edt(~inner, return_distances=False, return_indices=True)
    ext = PHOTO[idx[0], idx[1]]
    yy, xx = np.mgrid[0:PH * S, 0:PW * S]
    py, px = (yy + .5) / S - .5, (xx + .5) / S - .5
    up = np.stack([ndimage.map_coordinates(ext[..., k], [py, px], order=3, mode='nearest') for k in range(3)], -1)
    for _ in range(rounds):
        down = up.reshape(PH, S, PW, S, 3).mean((1, 3))
        up = np.clip(up + np.repeat(np.repeat(ext - down, S, 0), S, 1), 0, 1)
    return up


def background():
    """the photo with the gecko painted out: every gecko pixel takes the nearest background colour"""
    out = ndimage.binary_dilation(MASK, iterations=2)
    idx = ndimage.distance_transform_edt(out, return_distances=False, return_indices=True)
    return PHOTO[idx[0], idx[1]]


def alpha_matte():
    """how much of each photo pixel the gecko covers: 1 inside, 0 outside, and on the outline the
    mix of the gecko's colour just inside and the background's just outside that gives the pixel"""
    inner = ndimage.binary_erosion(MASK, iterations=1)
    idx = ndimage.distance_transform_edt(~inner, return_distances=False, return_indices=True)
    fg = PHOTO[idx[0], idx[1]]
    bg = background()
    band = ndimage.binary_dilation(MASK, iterations=1) & ~inner
    d = fg - bg
    dd = np.sum(d * d, -1)
    a = np.clip(np.sum((PHOTO - bg) * d, -1) / np.maximum(dd, 1e-6), 0, 1)
    alpha = MASK.astype(float)
    # only against the sky, where the background is smooth and far from the gecko's colours
    sky = (bg[..., 2] > bg[..., 0] + .03)
    use = band & (dd > .05) & sky
    alpha[use] = a[use]
    return alpha
