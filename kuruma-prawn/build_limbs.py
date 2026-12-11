"""Turn the fragmented skeleton branches (reference/appendages.json) into
clean, continuous limbs (reference/limbs.json).

1. Link branch ends that continue each other (close + same direction).
2. Concatenate the chains, drop specks.
3. Resample evenly, smooth the centreline, smooth + taper the radius.
4. Orient every limb base -> tip (base = end nearest the body).
"""
import json, os
import numpy as np
from PIL import Image
from scipy import ndimage as ndi

HERE = os.path.dirname(os.path.abspath(__file__))
REF = os.path.join(HERE, "reference")
br = [b for b in json.load(open(os.path.join(REF, "appendages.json"))) if len(b["pts"]) >= 2]

LINK_D, LINK_COS, MIN_LEN, STEP = 6.0, np.cos(np.radians(40)), 7.0, 1.5


def ends(b):
    P = np.array(b["pts"], float)
    k = min(4, len(P) - 1)
    d0 = P[0] - P[k]
    d1 = P[-1] - P[-1 - k]
    return [(P[0], d0 / (np.linalg.norm(d0) + 1e-9)), (P[-1], d1 / (np.linalg.norm(d1) + 1e-9))]


E = [ends(b) for b in br]
cands = []
for i in range(len(br)):
    for a in (0, 1):
        pa, da = E[i][a]
        for j in range(i + 1, len(br)):
            for c in (0, 1):
                pb, db = E[j][c]
                d = np.linalg.norm(pa - pb)
                if d > LINK_D:
                    continue
                cos = -np.dot(da, db)        # outward dirs should be opposite
                if cos < LINK_COS:
                    continue
                cands.append((d + 6 * (1 - cos), i, a, j, c))
cands.sort()
link = {}
parent = list(range(len(br)))


def find(x):
    while parent[x] != x:
        parent[x] = parent[parent[x]]
        x = parent[x]
    return x


for _, i, a, j, c in cands:
    if (i, a) in link or (j, c) in link or find(i) == find(j):
        continue
    link[(i, a)] = (j, c)
    link[(j, c)] = (i, a)
    parent[find(i)] = find(j)

# walk chains
seen = set()
chains = []
for i in range(len(br)):
    if i in seen:
        continue
    # find a free end of this chain
    start, end = i, 0
    cur, ce = i, 0
    visited = {i}
    while (cur, ce) in link:
        nj, nc = link[(cur, ce)]
        if nj in visited:
            break
        visited.add(nj)
        cur, ce = nj, 1 - nc
    start, sa = cur, ce          # (branch, end) at a free end
    pts, rad, rgb, depth = [], [], [], []
    cur, ce = start, sa
    while True:
        seen.add(cur)
        b = br[cur]
        P, R, C = np.array(b["pts"], float), np.array(b["r"], float), np.array(b["rgb"], float)
        if ce == 1:
            P, R, C = P[::-1], R[::-1], C[::-1]
        pts.append(P); rad.append(R); rgb.append(C); depth.append(b.get("depth", 0.5))
        other = (cur, 1 - ce)
        if other not in link:
            break
        nj, nc = link[other]
        if nj in seen:
            break
        cur, ce = nj, nc
    chains.append((np.vstack(pts), np.concatenate(rad), np.vstack(rgb), float(np.mean(depth))))

# body mask (legs opened away) to decide which end is the base
mask = np.asarray(Image.open(os.path.join(REF, "side_mask.png")).convert("L")) > 127


def model_body_mask():
    """Side silhouette of the modelled body shells (not the legs), in photo px."""
    import bpy
    from PIL import ImageDraw
    bpy.ops.wm.open_mainfile(filepath=os.path.join(HERE, "kuruma_prawn_real.blend"))
    dg = bpy.context.evaluated_depsgraph_get()
    im = Image.new("L", (mask.shape[1], mask.shape[0]), 0)
    dr = ImageDraw.Draw(im)
    for o in bpy.context.scene.objects:
        if o.type != "MESH" or o.name.startswith("Traced") or o.name == "Setae":
            continue
        me = bpy.data.meshes.new_from_object(o.evaluated_get(dg), depsgraph=dg)
        me.transform(o.matrix_world)
        V = np.array([(v.co.x / 0.04 + 300, 50 - v.co.z / 0.04) for v in me.vertices])
        for f in me.polygons:
            dr.polygon([tuple(V[i]) for i in f.vertices], fill=255)
        bpy.data.meshes.remove(me)
    return np.asarray(im) > 0


pbody = ndi.binary_opening(mask, structure=np.ones((3, 3)), iterations=5)
lab, n = ndi.label(pbody)
if n > 1:
    pbody = lab == (1 + int(np.argmax(ndi.sum(pbody, lab, range(1, n + 1)))))
pdist = ndi.distance_transform_edt(~pbody)     # photo outline: to spot outline strips
body = model_body_mask()
Image.fromarray((body * 255).astype(np.uint8)).save(os.path.join(REF, "_model_body_mask.png"))
dist, (iy, ix) = ndi.distance_transform_edt(~body, return_indices=True)


def dist_at(p):
    x, y = int(np.clip(round(p[0]), 0, mask.shape[1] - 1)), int(np.clip(round(p[1]), 0, mask.shape[0] - 1))
    return dist[y, x]


def gsmooth(a, s):
    if len(a) < 3:
        return a
    return ndi.gaussian_filter1d(a, s, axis=0, mode="nearest")


limbs = []
for P, R, C, depth in chains:
    seg = np.linalg.norm(np.diff(P, axis=0), axis=1)
    keep = np.concatenate([[True], seg > 1e-6])
    P, R, C = P[keep], R[keep], C[keep]
    if len(P) < 2:
        continue
    s = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))])
    L = s[-1]
    if L < MIN_LEN:
        continue
    m = max(3, int(L / STEP) + 1)
    t = np.linspace(0, L, m)
    P2 = np.stack([np.interp(t, s, P[:, 0]), np.interp(t, s, P[:, 1])], 1)
    R2 = np.interp(t, s, R)
    C2 = np.stack([np.interp(t, s, C[:, k]) for k in range(3)], 1)
    P2 = np.vstack([P2[:1], gsmooth(P2, 1.6)[1:-1], P2[-1:]]) if m > 4 else P2
    if dist_at(P2[-1]) < dist_at(P2[0]):
        P2, R2, C2 = P2[::-1], R2[::-1], C2[::-1]
    R2 = ndi.median_filter(R2, size=min(9, len(R2) | 1), mode="nearest")
    R2 = gsmooth(R2, 3.0)
    for i in range(1, len(R2)):            # taper: never thicken toward the tip
        R2[i] = min(R2[i], R2[i - 1])
    cap = min(3.2, float(np.median(R2)) * 1.4)   # a blob of overlapping legs is not one thick leg
    R2 = np.clip(np.minimum(R2, cap) * 0.9, 0.7, None)
    near = np.mean([pdist[int(np.clip(round(q[1]), 0, mask.shape[0] - 1)), int(np.clip(round(q[0]), 0, mask.shape[1] - 1))] <= 2.5 for q in P2])
    static = bool(near > 0.85)
    if static and (P2[:, 0].max() > 240 or P2[:, 1].max() < 35):      # outline strips (abdomen, rostrum crest), not limbs
        continue
    limbs.append({"pts": P2.round(2).tolist(), "r": R2.round(3).tolist(),
                  "rgb": gsmooth(C2, 2).round(1).tolist(), "depth": depth,
                  "len": round(float(L), 1), "static": static, "base_dist": round(float(dist_at(P2[0])), 1)})


# Legs whose upper part is hidden in the photo start in mid-air. Give each one
# a straight upper segment from the nearest point of the body (its coxa), unless
# it already touches another limb (then it hangs from that limb in the rig).
order = sorted(range(len(limbs)), key=lambda k: limbs[k]["base_dist"])
done = []
for k in order:
    L = limbs[k]
    P = np.array(L["pts"])
    if not L["static"] and L["base_dist"] > 3:
        touch = L["len"] < 70 and any(np.min(np.linalg.norm(np.array(limbs[j]["pts"]) - P[0], axis=1)) < 5 for j in done if not limbs[j]["static"])
        if not touch:
            x, y = int(round(P[0, 0])), int(round(P[0, 1]))
            bx, by = ix[y, x], iy[y, x]
            v = np.array([bx, by], float) - P[0]
            v /= np.linalg.norm(v) + 1e-9
            root = np.array([bx, by], float) + v * 3          # sink 3 px into the body
            n = max(2, int(np.linalg.norm(root - P[0]) / STEP))
            seg = np.linspace(root, P[0], n + 1)[:-1]
            r0 = L["r"][0]
            L["pts"] = seg.round(2).tolist() + L["pts"]
            L["r"] = [round(r0 * 1.1, 3)] * len(seg) + L["r"]
            L["rgb"] = [L["rgb"][0]] * len(seg) + L["rgb"]
            L["len"] = round(L["len"] + float(np.linalg.norm(root - P[0])), 1)
            L["bridged"] = round(float(np.linalg.norm(root - P[0])), 1)
            L["base_dist"] = 0.0
    done.append(k)
print("bridged", sum(1 for l in limbs if "bridged" in l), [l["bridged"] for l in limbs if "bridged" in l])

json.dump(limbs, open(os.path.join(REF, "limbs.json"), "w"))
print(f"{len(br)} fragments -> {len(chains)} chains -> {len(limbs)} limbs")
print("lengths:", sorted(int(l['len']) for l in limbs))
