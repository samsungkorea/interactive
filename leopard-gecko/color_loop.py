"""One step of the colour feedback: compare a render through the photo's camera with the photo,
pixel by pixel on the body and the near legs, and fold the ratio into reference/color_corr.npz.

  python3 color_loop.py renders/cam_render.png
"""
import os, sys
import numpy as np
from PIL import Image
from scipy import ndimage
import photo_fit as PF

HERE = os.path.dirname(os.path.abspath(__file__))
render = np.asarray(Image.open(sys.argv[1]).convert('RGB')).astype(float) / 255
S = render.shape[1] // PF.PW
render = render.reshape(PF.PH, S, PF.PW, S, 3).mean((1, 3))
pm = np.load(os.path.join(HERE, 'renders', 'photo_map.npz'))
who, par, ok = pm['who'], pm['par'], pm['ok']
_, dark = PF.spots()
ok = ok & ~ndimage.binary_dilation(dark, iterations=1) & (render.sum(-1) > .06)
ok &= ndimage.binary_erosion(ok, iterations=1)
S_BINS = np.arange(0, PF.S_TB + .35, .1)
SN_BINS = np.linspace(-1, 1, 21)
U_BINS = np.linspace(0, 1, 25)
NZ_BINS = np.linspace(-1, 1, 11)
path = os.path.join(HERE, 'reference', 'color_corr.npz')
old = dict(np.load(path)) if os.path.exists(path) else {}


def grid(ka, kb, ratio, ba, bb, sigma):
    na, nb = len(ba), len(bb)
    ia = np.clip(np.round(np.interp(ka, ba, np.arange(na))).astype(int), 0, na - 1)
    ib = np.clip(np.round(np.interp(kb, bb, np.arange(nb))).astype(int), 0, nb - 1)
    acc = np.zeros((na, nb, 3)); cnt = np.zeros((na, nb))
    np.add.at(acc, (ia, ib), np.log(ratio)); np.add.at(cnt, (ia, ib), 1)
    w = ndimage.gaussian_filter(cnt, sigma, mode='nearest')
    a = np.stack([ndimage.gaussian_filter(acc[..., k], sigma, mode='nearest') for k in range(3)], -1)
    # where the photo shows little, the correction fades to none
    lg = a / (w[..., None] + .5)
    return np.exp(np.clip(lg, -.8, .8))


def err(m):
    return np.abs(PF.PHOTO[m] - render[m]).mean() * 255


out = {}
m = ok & (who == 0)
ratio = (PF.PHOTO[m] + .01) / (render[m] + .01)
out['body'] = np.clip(old.get('body', 1) * grid(par[m][:, 0], par[m][:, 1], ratio, S_BINS, SN_BINS, (2.5, 1.5)), .15, 4)
print(f'body: mean |photo - render| = {err(m):.1f} / 255 over {m.sum()} px')
for i in (0, 2):
    m = ok & (who == 1 + i)
    if m.sum() < 10:
        continue
    ratio = (PF.PHOTO[m] + .01) / (render[m] + .01)
    out[f'limb{i}'] = old.get(f'limb{i}', 1) * grid(par[m][:, 0], par[m][:, 2], ratio, U_BINS, NZ_BINS, (1.5, 1.2))
    print(f'limb {i}: mean |photo - render| = {err(m):.1f} / 255 over {m.sum()} px')
np.savez_compressed(path, **out)
