"""Export the prawn as an articulated GLB: one node per body joint.

Hierarchy (pivots at the real articulations, measured on the mesh):
  Body (carapace + rostrum + eyes)
   └ Seg1 └ Seg2 └ ... └ Seg6 └ Tail (telson + uropods + setae)
Every traced appendage becomes its own node, pivoting at its base and
parented to the body part it grows from:
  Leg_<i>_<side>   on the carapace (antennae, maxillipeds, walking legs)
  Pleo<k>_<i>_<side> on abdominal segment k (swimmerets)
Colour is the side-photo projection baked to UVs in rest pose.
"""
import os, sys, bpy, bmesh
from mathutils import Vector, Matrix

HERE = os.path.dirname(os.path.abspath(__file__))
S = 0.04
OUT = sys.argv[-1] if sys.argv[-1].endswith(".glb") else os.path.join(HERE, "kuruma_prawn_rig.glb")
JOINT_PX = [240.0, 285.0, 327.0, 368.0, 408.0, 446.0, 492.0]   # body|s1|s2|..|s6|tail
JX = [(p - 300) * S for p in JOINT_PX]
CHAIN = ["Body", "Seg1", "Seg2", "Seg3", "Seg4", "Seg5", "Seg6", "Tail"]

bpy.ops.wm.open_mainfile(filepath=os.path.join(HERE, "kuruma_prawn_real.blend"))
dg = bpy.context.evaluated_depsgraph_get()


def world_bm(o):
    me = bpy.data.meshes.new_from_object(o.evaluated_get(dg), depsgraph=dg)
    me.transform(o.matrix_world)
    b = bmesh.new()
    b.from_mesh(me)
    bpy.data.meshes.remove(me)
    uv = b.loops.layers.uv.verify()
    for f in b.faces:
        for l in f.loops:
            x, _, z = l.vert.co
            l[uv].uv = (x / (S * 600) + 0.5, z / (S * 209) + 1 - 50 / 209)
    return b


def chain_index(x):
    i = 0
    while i < len(JX) and x > JX[i]:
        i += 1
    return i


parts = {n: [] for n in CHAIN}   # node -> list of bmesh
apps = []                        # (name, bmesh, base, parent)
for o in list(bpy.context.scene.objects):
    if o.type != "MESH":
        continue
    b = world_bm(o)
    n = o.name
    if n.startswith("Abdomen_"):
        parts["Seg" + n.split("_")[1]].append(b)
    elif n in ("Telson", "Setae") or n.startswith("Uropod"):
        parts["Tail"].append(b)
    elif n.startswith("Traced_"):
        b.free()                      # replaced by the cleaned limbs below
    else:
        parts["Body"].append(b)

# Joint pivots: on the mid-plane, 30% down from the dorsal surface at the joint.
allv = [v.co for n in CHAIN[1:] for b in parts[n] for v in b.verts]
pivots = {"Body": Vector((0, 0, 0))}
for k, x in enumerate(JX):
    near = [c.z for c in allv if abs(c.x - x) < 0.12]
    zt, zb = max(near), min(near)
    pivots[CHAIN[k + 1]] = Vector((x, 0, zt - 0.3 * (zt - zb)))
    print(CHAIN[k + 1], "pivot", round(x, 3), round(zt - 0.3 * (zt - zb), 3))

for o in list(bpy.data.objects):
    bpy.data.objects.remove(o)

mat = bpy.data.materials.new("Shell")
mat.use_nodes = True
nt = mat.node_tree
bsdf = nt.nodes["Principled BSDF"]
bsdf.inputs["Roughness"].default_value = 0.4
tex = nt.nodes.new("ShaderNodeTexImage")
tex.image = bpy.data.images.load(os.path.join(HERE, "reference", "_photo_ext.png"))
tex.extension = "EXTEND"
nt.links.new(tex.outputs["Color"], bsdf.inputs["Base Color"])

col = bpy.context.scene.collection
total = 0


def make(name, bms, pivot, parent, decimate):
    global total
    acc = bmesh.new()
    for b in bms:
        tmp = bpy.data.meshes.new("t")
        b.to_mesh(tmp)
        acc.from_mesh(tmp)
        bpy.data.meshes.remove(tmp)
    bmesh.ops.translate(acc, verts=acc.verts, vec=-pivot)
    me = bpy.data.meshes.new(name)
    acc.to_mesh(me)
    acc.free()
    for a in list(me.color_attributes):
        me.color_attributes.remove(a)
    for uvl in list(me.uv_layers)[1:]:
        me.uv_layers.remove(uvl)
    me.materials.clear()
    me.materials.append(mat)
    ob = bpy.data.objects.new(name, me)
    col.objects.link(ob)
    ob.location = pivot
    if parent is not None:
        ob.parent = parent
        ob.matrix_parent_inverse = parent.matrix_world.inverted()
    bpy.context.view_layer.update()
    if decimate < 1 and len(me.polygons) > 3000:
        d = ob.modifiers.new("dec", "DECIMATE")
        d.ratio = decimate
        bpy.context.view_layer.objects.active = ob
        bpy.ops.object.modifier_apply(modifier="dec")
    for p in me.polygons:
        p.use_smooth = True
    total += len(me.polygons)
    return ob


# ---------------------------------------------------------------------------
import json, math
import numpy as np

LIMBS = json.load(open(os.path.join(HERE, "reference", "limbs.json")))


def wpt(x, y):
    return np.array([(x - 300) * S, 0.0, (50 - y) * S])


def tube_bm(P, R, ring=12, cap=4):
    """Closed tube along P (n,3) with radii R and hemispherical end caps."""
    n = len(P)
    T = np.gradient(P, axis=0)
    T /= np.linalg.norm(T, axis=1)[:, None] + 1e-12
    ref = np.array([0.0, 1.0, 0.0])
    N = np.cross(T[0], ref)
    if np.linalg.norm(N) < 1e-6:
        N = np.cross(T[0], [1.0, 0, 0])
    N /= np.linalg.norm(N)
    frames = []
    for i in range(n):
        if i:
            N = N - np.dot(N, T[i]) * T[i]
            N /= np.linalg.norm(N) + 1e-12
        frames.append((N.copy(), np.cross(T[i], N)))
    rings = []   # (centre, N, B, radius)
    for k in range(cap, 0, -1):
        a = k / cap * math.pi / 2
        rings.append((P[0] - T[0] * R[0] * math.sin(a), *frames[0], R[0] * math.cos(a)))
    for i in range(n):
        rings.append((P[i], *frames[i], R[i]))
    for k in range(1, cap + 1):
        a = k / cap * math.pi / 2
        rings.append((P[-1] + T[-1] * R[-1] * math.sin(a), *frames[-1], R[-1] * math.cos(a)))
    b = bmesh.new()
    rv = []
    for c, Nn, Bn, r in rings:
        if r < 1e-5:
            rv.append([b.verts.new(c)])
            continue
        rv.append([b.verts.new(c + (math.cos(t) * Nn + math.sin(t) * Bn) * r)
                   for t in np.linspace(0, 2 * math.pi, ring, endpoint=False)])
    for A, B_ in zip(rv[:-1], rv[1:]):
        if len(A) == 1 and len(B_) == 1:
            continue
        for q in range(ring):
            if len(A) == 1:
                b.faces.new((A[0], B_[q], B_[(q + 1) % ring]))
            elif len(B_) == 1:
                b.faces.new((A[q], B_[0], A[(q + 1) % ring]))
            else:
                b.faces.new((A[q], B_[q], B_[(q + 1) % ring], A[(q + 1) % ring]))
    bmesh.ops.recalc_face_normals(b, faces=b.faces)
    uv = b.loops.layers.uv.verify()
    for f in b.faces:
        for l in f.loops:
            x, _, z = l.vert.co
            l[uv].uv = (x / (S * 600) + 0.5, z / (S * 209) + 1 - 50 / 209)
    return b


_bvh = {}


def body_bvh(ob):
    from mathutils.bvhtree import BVHTree
    if ob.name not in _bvh:
        M = ob.matrix_world
        _bvh[ob.name] = BVHTree.FromPolygons([M @ v.co for v in ob.data.vertices],
                                             [tuple(f.vertices) for f in ob.data.polygons])
    return _bvh[ob.name]


def build_limbs(nodes):
    """Every limb is its own chain: body -> seg0 -> seg1 -> ... -> tip.
    No limb hangs from another limb. Each one gets its own depth lane so that
    no two tubes touch anywhere along their length (checked in 3D)."""
    order = sorted(range(len(LIMBS)), key=lambda k: (LIMBS[k]["static"], LIMBS[k]["pts"][0][0]))
    lanes = []          # (points (n,3), radii) of placed legs, side +1
    report = []
    kinds = {}
    for k in order:
        L = LIMBS[k]
        P = np.array(L["pts"], float)
        R = np.maximum(np.array(L["r"], float) * S, 0.012)
        Lpx = L["len"]
        bx = (P[0, 0] - 300) * S
        ci = chain_index(bx)
        if L["static"]:
            kind = "S"
        elif ci == 0:
            kind = "A" if (P[0, 0] < 120 or Lpx > 170) else "W"
        else:
            kind = "P%d" % ci if ci < 7 else "T"
        kinds[k] = kind
        nseg = 1 if L["static"] or Lpx < 12 else 2 if Lpx < 30 else 3 if Lpx < 70 else 4 if Lpx < 120 else 5
        cuts = np.linspace(0, len(P) - 1, nseg + 1).round().astype(int)
        t = np.linspace(0, 1, len(P))
        splay = 0 if kind == "S" else 0.45 * min(1, Lpx / 40) * t ** 1.3

        fb = [False]

        def path(y0, yr=None, dz=0.0):
            Wp = np.array([wpt(x, y) for x, y in P])
            yr = y0 if yr is None else yr
            e = np.clip(t / 0.25, 0, 1)
            Wp[:, 1] = -(yr + (y0 - yr) * e * e * (3 - 2 * e) + splay)
            # Root not on the body at this depth? Continue the leg straight back, staying in
            # its own lane, until it enters the body (so roots of neighbours stay apart).
            bv = body_bvh(nodes[CHAIN[ci]])
            kk = min(4, len(Wp) - 1)
            dirv = Wp[0] - Wp[kk]
            dirv[1] = 0
            dirv /= np.linalg.norm(dirv) + 1e-9
            loc, nor, _, d = bv.find_nearest(Vector(Wp[0]))
            if loc is not None and d > 0.01:
                hit = bv.ray_cast(Vector(Wp[0]), Vector(dirv), 2.5)[0]
                if hit is None:
                    up = np.array([0.0, 0.0, 1.0])
                    hit = bv.ray_cast(Vector(Wp[0]), Vector(up), 2.5)[0]
                    dirv = up if hit is not None else dirv
                if hit is not None:
                    dd = (hit - Vector(Wp[0])).length
                    inner = np.array(hit) + dirv * 0.05
                else:
                    # body too narrow here (head tip): aim at a nearby surface point, shifted
                    # up/down by dz so that neighbours do not converge on one spot
                    fb[0] = True
                    loc = bv.find_nearest(Vector(Wp[0] + np.array([0.0, 0.0, dz])))[0]
                    dd = (loc - Vector(Wp[0])).length
                    inner = np.array(loc) + (np.array(loc) - Wp[0]) / dd * 0.05
                n = max(2, int(np.ceil((dd + 0.05) / 0.05)))
                return np.linspace(inner, Wp[0], n + 1)[:-1], Wp
            return np.zeros((0, 3)), Wp

        def whole(y0, yr=None, dz=0.0):
            stub, Wp = path(y0, yr, dz)
            return np.vstack([stub, Wp]), np.concatenate([np.full(len(stub), R[0]), R])

        if L["static"]:
            y0, clear = 0.15 + 0.35 * L["depth"], None
        else:
            best = (-1e9, 0.15, 0.15, 0.0)
            found = False
            for y0 in np.arange(0.15, 1.4, 0.02):
                for yr in np.arange(0.15, min(y0, 0.75) + 1e-9, 0.04):
                    for dz in (0.0, 0.14, -0.14, 0.28, -0.28, 0.42, -0.42, 0.56, -0.56):
                        fb[0] = False
                        Wp, Rw = whole(y0, yr, dz)
                        c = 1e9
                        for Q, QR in lanes:
                            d = np.linalg.norm(Wp[:, None, :] - Q[None, :, :], axis=2) - (Rw[:, None] + QR[None, :])
                            c = min(c, d.min())
                            if c < best[0]:
                                break
                        if c > best[0]:
                            best = (c, y0, yr, dz)
                        found = c >= 0.03
                        if found or not fb[0]:
                            break
                    if found:
                        break
                if found:
                    break
            clear, y0, yr, dz = best
            lanes.append(whole(y0, yr, dz))
            report.append({"leg": k, "kind": kind, "len_px": Lpx, "root": L["root"], "segments": nseg,
                           "lane_cm": round(float(y0), 2),
                           "clearance_px": None if clear > 1e8 else round(float(clear / S), 2)})
        stub, Wp1 = path(y0, None, 0.0) if L["static"] else path(y0, yr, dz)
        for side in (1, -1):
            Wp, st = Wp1.copy(), stub.copy()
            if side < 0:
                Wp[:, 1] *= -1
                st[:, 1] *= -1
            prev = None
            for si in range(nseg):
                a, b_ = cuts[si], max(cuts[si + 1], cuts[si] + 1)
                pts, rr = Wp[a:b_ + 1], R[a:b_ + 1]
                if len(pts) < 2:
                    continue
                parent = prev if prev is not None else nodes[CHAIN[ci]]
                if prev is None and len(st):
                    pts = np.vstack([st, pts])
                    rr = np.concatenate([np.full(len(st), rr[0]), rr])
                prev = make(f"L_{kind}_{k}_{side}_{si}", [tube_bm(pts, rr)], Vector(pts[0]), parent, 1.0)
    ids = [r["leg"] for r in report]
    for a in range(len(lanes)):
        for b in range(a + 1, len(lanes)):
            (Q1, R1), (Q2, R2) = lanes[a], lanes[b]
            d = np.linalg.norm(Q1[:, None, :] - Q2[None, :, :], axis=2) - (R1[:, None] + R2[None, :])
            if d.min() < 0.03:
                i1, i2 = np.unravel_index(d.argmin(), d.shape)
                print("PAIR", ids[a], ids[b], round(float(d.min() / S), 2), "px at", i1, len(Q1), i2, len(Q2), Q1[i1].round(2), Q2[i2].round(2))
    json.dump(report, open(os.path.join(HERE, "reference", "leg_report.json"), "w"), indent=1)
    bad = [r for r in report if r["clearance_px"] is not None and r["clearance_px"] < 0]
    print("limbs", len(LIMBS), "kinds", {v: list(kinds.values()).count(v) for v in set(kinds.values())})
    print("legs", len(report), "touching another leg:", len(bad), [(r["leg"], r["clearance_px"]) for r in bad],
          "max lane", max(r["lane_cm"] for r in report))


nodes = {}
prev = None
for n in CHAIN:
    nodes[n] = make(n, parts[n], pivots[n], prev, 1.0)
    prev = nodes[n]
build_limbs(nodes)

# Centre the whole prawn: shift the root so the bounding box centre is at origin.
bpy.context.view_layer.update()
pts = [o.matrix_world @ Vector(c) for o in bpy.data.objects for c in o.bound_box]
c = sum(pts, Vector()) / len(pts)
nodes["Body"].location -= c
print("faces", total, "nodes", len(bpy.data.objects))

for o in bpy.data.objects:
    o.select_set(True)
bpy.ops.export_scene.gltf(filepath=OUT, export_format="GLB", use_selection=True, export_yup=True,
                          export_animations=False)
print("wrote", OUT, os.path.getsize(OUT))
