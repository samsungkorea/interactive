"""Check the exported GLB against decapod anatomy and against the photo.
  1. counts and structure per body side
  2. every appendage hangs from the correct body part, roots attached
  3. no two appendages intersect at rest
  4. side silhouette vs the photo mask (IoU)
"""
import bpy, sys, os, collections
import numpy as np
from mathutils.bvhtree import BVHTree
from PIL import Image, ImageDraw
HERE = os.path.dirname(os.path.abspath(__file__))
S = 0.04
bpy.ops.wm.read_factory_settings(use_empty=True)
bpy.ops.import_scene.gltf(filepath=sys.argv[-1])
bpy.context.view_layer.update()
ok = True


def say(good, msg):
    global ok
    ok &= bool(good)
    print("CHECK", "ok  " if good else "FAIL", msg)


app = collections.defaultdict(dict)          # (kind, id, side) -> {bone index: object}
for o in bpy.data.objects:
    k = o.name.split("_")
    if k[0] == "L":
        app[(k[1], int(k[2]), int(k[3]))][int(k[4])] = o


def chain_len(segs):                          # longest parent->child chain
    best = 0
    for o in segs.values():
        n, p = 1, o.parent
        while p in segs.values():
            n, p = n + 1, p.parent
        best = max(best, n)
    return best


def kids(o):
    return [c for c in o.children if c.name.startswith("L_")]


for side in (1, -1):
    tag = "near" if side > 0 else "far"
    walk = sorted(k for k in app if k[0] == "W" and k[2] == side)
    say(len(walk) == 5, f"{tag}: 5 walking legs (found {len(walk)})")
    say(all(len(app[k]) == 7 and chain_len(app[k]) == 7 for k in walk), f"{tag}: each walking leg is one chain of 7 podomeres")
    say(all(app[k][0].parent.name == "Body" for k in walk), f"{tag}: walking legs attach to the cephalothorax")
    xs = [app[k][1].matrix_world.translation.x for k in walk]
    say(xs == sorted(xs), f"{tag}: walking-leg roots lie in one row, front to back")
    pleo = sorted(k for k in app if k[0].startswith("P") and k[2] == side)
    say(len(pleo) == 5, f"{tag}: 5 swimmerets (found {len(pleo)})")
    say(all(app[k][0].parent.name == f"Seg{k[0][1:]}" for k in pleo), f"{tag}: one swimmeret on each of abdominal segments 1-5")
    say(all(len(app[k]) == 3 and len(kids(app[k][0])) == 2 for k in pleo), f"{tag}: each swimmeret = protopod + 2 rami")
    ant = [k for k in app if k[0] == "A" and k[2] == side]
    say(len(ant) == 2, f"{tag}: antennule + antenna (found {len(ant)})")
    a1, a2 = app[("A", 1, side)], app[("A", 2, side)]
    say(len(kids(a1[0])) == 2, f"{tag}: antennule carries 2 flagella")
    say(len(kids(a2[0])) == 2 and chain_len(a2) >= 6, f"{tag}: antenna = peduncle + scale + 1 long flagellum")
    tip = max(a2.values(), key=lambda o: chain_len({0: o, **{i: p for i, p in a2.items()}}))
    say(a2[0].parent.name == "Body" and a2[0].matrix_world.translation.x < app[walk[0]][0].matrix_world.translation.x,
        f"{tag}: antenna starts on the head, in front of the legs")
    mx = [k for k in app if k[0] in ("M", "S") and k[2] == side]
    say(len(mx) == 3, f"{tag}: 3 maxillipeds (found {len(mx)})")

# roots attached to their body part
loose = []
for key, segs in app.items():
    o, p = segs[0], segs[0].parent
    tp = BVHTree.FromPolygons([p.matrix_world @ v.co for v in p.data.vertices], [tuple(f.vertices) for f in p.data.polygons])
    to = BVHTree.FromPolygons([o.matrix_world @ v.co for v in o.data.vertices], [tuple(f.vertices) for f in o.data.polygons])
    if not to.overlap(tp):
        loose.append(key)
say(not loose, f"all {len(app)} appendage roots are embedded in their body part {loose[:6]}")

# intersections at rest
trees = {}
for key, segs in app.items():
    V, F = [], []
    for o in segs.values():
        b = len(V)
        V += [o.matrix_world @ v.co for v in o.data.vertices]
        F += [tuple(b + i for i in f.vertices) for f in o.data.polygons]
    trees[key] = BVHTree.FromPolygons(V, F)
keys = list(app)
hits = [(a, b) for i, a in enumerate(keys) for b in keys[i + 1:] if a[2] == b[2] and trees[a].overlap(trees[b])]
say(not hits, f"appendage pairs intersecting at rest: {len(hits)} {hits[:6]}")

# silhouette vs photo
mask = np.asarray(Image.open(os.path.join(HERE, "reference", "side_mask.png")).convert("L")) > 127
k = 4
im = Image.new("L", (mask.shape[1] * k, mask.shape[0] * k), 0)
dr = ImageDraw.Draw(im)
allv = []
for o in bpy.data.objects:
    if o.type == "MESH":
        allv.append((o, [o.matrix_world @ v.co for v in o.data.vertices]))
cx = None
for o, V in allv:
    if o.name == "Body":
        ref = o
# the export recentres the model; undo that using the eye-independent body origin stored in the manifest
off = np.array(bpy.data.objects["Body"].matrix_world.translation)
for o, V in allv:
    P = [(((v.x - off[0]) / S + 300) * k, (50 - (v.z - off[2]) / S) * k) for v in V]
    for f in o.data.polygons:
        dr.polygon([P[i] for i in f.vertices], fill=255)
mod = np.asarray(im.resize((mask.shape[1], mask.shape[0]), Image.BOX)) > 127
iou = (mod & mask).sum() / (mod | mask).sum()
print("CHECK silhouette IoU vs photo: %.3f  (photo-only %d px, model-only %d px)" % (iou, (mask & ~mod).sum(), (mod & ~mask).sum()))
d = np.zeros(mask.shape + (3,), np.uint8) + 255
d[mask & mod] = (200, 200, 200); d[mask & ~mod] = (220, 40, 40); d[mod & ~mask] = (40, 80, 220)
Image.fromarray(d).resize((1800, 627), Image.NEAREST).save(os.path.join(HERE, "renders", "anatomy_diff.png"))
print("CHECK RESULT", "all structure checks passed" if ok else "SOME CHECKS FAILED")
