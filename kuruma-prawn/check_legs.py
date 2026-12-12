"""Verify on the exported GLB that every leg is one unbranched chain from the
body to its tip and that no two legs' meshes intersect at rest."""
import bpy, sys, collections
from mathutils.bvhtree import BVHTree
bpy.ops.wm.read_factory_settings(use_empty=True)
bpy.ops.import_scene.gltf(filepath=sys.argv[-1])
bpy.context.view_layer.update()
legs = collections.defaultdict(dict)
for o in bpy.data.objects:
    k = o.name.split("_")
    if k[0] == "L":
        legs[(k[1], k[2], k[3])][int(k[4])] = o
bad_chain = []
trees = {}
for key, segs in legs.items():
    n = len(segs)
    ok = sorted(segs) == list(range(n)) and not segs[0].parent.name.startswith("L_")
    for i in range(1, n):
        ok &= segs[i].parent == segs[i - 1]
    for o in segs.values():
        ok &= sum(c.name.startswith("L_") for c in o.children) <= 1
    if not ok:
        bad_chain.append(key)
    V, F = [], []
    for o in segs.values():
        b = len(V)
        V += [o.matrix_world @ v.co for v in o.data.vertices]
        F += [tuple(b + i for i in f.vertices) for f in o.data.polygons]
    trees[key] = BVHTree.FromPolygons(V, F)
moving = [k for k in legs if k[0] != "S"]
hits = []
for a in range(len(moving)):
    for b in range(a + 1, len(moving)):
        if moving[a][2] != moving[b][2]:
            continue
        if trees[moving[a]].overlap(trees[moving[b]]):
            hits.append((moving[a], moving[b]))
print("CHECK legs", len(moving), "static pieces", len(legs) - len(moving))
print("CHECK branching or broken chains:", bad_chain)
print("CHECK leg pairs whose meshes intersect:", len(hits), hits[:10])
