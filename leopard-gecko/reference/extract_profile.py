"""Per-column dorsal and ventral outline of the gecko in reference/side_photo.jpg.
Pixel classes: sky (blue), rock (tan), gecko (everything else). Writes side_mask.png and side_profile.json."""
import json, os
import numpy as np
from PIL import Image
HERE = os.path.dirname(os.path.abspath(__file__))
im = np.asarray(Image.open(os.path.join(HERE, 'side_photo.jpg')).convert('RGB')).astype(float)
r, g, b = im[..., 0], im[..., 1], im[..., 2]
sky = (b > r + 6) & (b > 150)
rock = (r > g + 18) & (g > b + 12) & (b / np.maximum(r, 1) > .42) & (g / np.maximum(r, 1) < .78) & (r < 235)
gecko = ~sky & ~rock
H, W = gecko.shape
# keep the largest connected blob, close small holes
from scipy import ndimage
lab, n = ndimage.label(ndimage.binary_opening(gecko, iterations=1))
big = lab == (np.argmax(np.bincount(lab.ravel())[1:]) + 1)
big = ndimage.binary_closing(big, iterations=2)
big = ndimage.binary_fill_holes(big)
from PIL import ImageDraw
_im = Image.fromarray((big * 255).astype(np.uint8)); _d = ImageDraw.Draw(_im)
# traced by hand on the photo: shaded throat/chest, and the far front leg with its foot
_d.polygon([(70, 44), (80, 46), (88, 50), (96, 55), (104, 60), (106, 69), (104, 69), (96, 64), (88, 58), (80, 53), (72, 49)], fill=255)
_d.polygon([(86, 60), (90, 64), (85, 71), (80, 76), (76, 79), (68, 80), (61, 79), (63, 76), (71, 74), (76, 68), (80, 61)], fill=255)
big = np.asarray(_im) > 127
# the belly's lower edge between the legs, read on the photo; below it is shadow on the rock
_bx = np.array([108, 115, 122, 130, 138, 146, 154, 161.]); _by = np.array([71, 73, 74.5, 76, 77.5, 78.5, 79, 79.])
for _x in range(108, 162):
    big[int(round(np.interp(_x, _bx, _by))):, _x] = False
Image.fromarray((big * 255).astype(np.uint8)).save(os.path.join(HERE, 'side_mask.png'))
cols = {}
for x in range(W):
    ys = np.nonzero(big[:, x])[0]
    if len(ys) == 0:
        continue
    top = int(ys[0])
    # first gap below the top run = belly line (legs and shadow come later)
    run = top
    while run + 1 < H and big[run + 1, x]:
        run += 1
    cols[x] = (top, run)
json.dump({'W': W, 'H': H, 'cols': cols}, open(os.path.join(HERE, 'side_profile.json'), 'w'))
vis = (im * .35).astype(np.uint8)
vis[big] = (np.array([255, 255, 255]) * .4 + im[big] * .6).astype(np.uint8)
for x, (t, bt) in cols.items():
    vis[t, x] = (255, 0, 0); vis[bt, x] = (0, 120, 255)
Image.fromarray(vis).resize((W * 4, H * 4), Image.NEAREST).save('/tmp/claude-0/s/517490529632/scratchpad/mask_vis.png')
print(W, H, len(cols))
