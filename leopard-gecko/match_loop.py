"""Render-and-compare step of the photo match.

A render through the photo's camera (4x the photo's resolution, transparent background) is
compared with the photo pixel by pixel. The ratio of the two, in linear light, is folded into
reference/color_corr4.npy, the per-pixel lighting correction the build applies to the colours
it takes from the photo. Prints how far the render is from the photo.

  python3 match_loop.py renders/cam_render.png
"""
import os, sys
import numpy as np
from PIL import Image
from scipy import ndimage
import photo_fit as PF

HERE = os.path.dirname(os.path.abspath(__file__))
SS = 4
rgba = np.asarray(Image.open(sys.argv[1]).convert('RGBA')).astype(float) / 255
rgb, alpha = rgba[..., :3], rgba[..., 3]


def to_lin(c):
    c = np.clip(c, 0, 1)
    return np.where(c <= .04045, c / 12.92, ((c + .055) / 1.055) ** 2.4)


def to_srgb(c):
    c = np.clip(c, 0, 1)
    return np.where(c <= .0031308, c * 12.92, 1.055 * c ** (1 / 2.4) - .055)


target = PF.target4(SS)
# the build colours texels with exactly this target; the render should show it back
path = os.path.join(HERE, 'reference', os.environ.get('CORR', 'color_corr_rig.npy'))
corr = np.load(path) if os.path.exists(path) else np.ones_like(target)
# the screenshot's colour is the model's own where it covers part of a pixel; only pixels whose colour
# is the photo's own are corrected (edge-on surfaces carry the build's pattern instead)
share = np.load(os.path.join(HERE, 'renders', 'photo_share4.npy'))
ok = (alpha > .3) & (share > .5)
ratio = (to_lin(target) + 2e-3) / (to_lin(rgb) + 2e-3)
step = np.where(ok[..., None], ratio, 1.0)
corr = np.clip(corr * step, .6, 1.8)
# pixels the render does not fully cover keep the correction of their covered neighbours
filled = ok.copy()
idx2 = ndimage.distance_transform_edt(~filled, return_distances=False, return_indices=True)
corr = np.where(filled[..., None], corr, corr[idx2[0], idx2[1]])
if '--dry' not in sys.argv:
    np.save(path, corr.astype(np.float32))

# how close is it: the render laid over the photo, at the photo's own resolution
bg = PF.background()                                      # the photo with the gecko painted out
bg4 = np.repeat(np.repeat(bg, SS, 0), SS, 1)
comp = to_lin(rgb) * alpha[..., None] + to_lin(bg4) * (1 - alpha[..., None])
comp = to_srgb(comp.reshape(PF.PH, SS, PF.PW, SS, 3).mean((1, 3)))
d = np.abs(comp - PF.PHOTO) * 255
m = PF.MASK
print(f'render over photo, inside the gecko ({m.sum()} px): mean |diff| {d[m].mean():.2f}/255, '
      f'median {np.median(d[m].max(-1)):.1f}, 95th pct {np.percentile(d[m].max(-1), 95):.1f}, '
      f'max {d[m].max():.0f}; whole frame mean {d.mean():.2f}/255')
inn = ndimage.binary_erosion(m, iterations=1)
print(f'  away from the outline ({inn.sum()} px): mean {d[inn].mean():.2f}/255, 95th pct {np.percentile(d[inn].max(-1), 95):.1f}')
np.save(os.path.join(HERE, 'renders', 'comp.npy'), comp)
