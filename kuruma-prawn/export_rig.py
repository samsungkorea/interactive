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
    order = sorted(range(len(LIMBS)), key=lambda k: LIMBS[k]["base_dist"])
    placed = {}   # (k, side) -> list of (px points, node) per segment
    kinds = {}
    for k in order:
        L = LIMBS[k]
        P = np.array(L["pts"], float)
        R = np.array(L["r"], float) * S
        Lpx = L["len"]
        nseg = 1 if L["static"] or Lpx < 12 else 2 if Lpx < 30 else 3 if Lpx < 70 else 5
        cuts = np.linspace(0, len(P) - 1, nseg + 1).round().astype(int)
        # where does it attach?
        par_k, par_seg = None, None
        if L["base_dist"] > 3:
            best = 5.0
            for (kk, sd), segs in placed.items():
                if sd != 1 or LIMBS[kk]["static"]:
                    continue
                for si, (pp, _, _y) in enumerate(segs):
                    d = np.min(np.linalg.norm(pp - P[0], axis=1))
                    if d < best:
                        best, par_k, par_seg = d, kk, si
        bx = (P[0, 0] - 300) * S
        if par_k is not None:
            kind = kinds[par_k]
            pp_all = np.vstack([q[0] for q in placed[(par_k, 1)]])
            pidx = int(np.argmin(np.linalg.norm(pp_all - P[0], axis=1)))
        elif L["static"]:
            kind = "S"
        else:
            ci = chain_index(bx)
            kind = "A" if (ci == 0 and P[0, 0] < 130 and Lpx > 25) else "W" if ci == 0 else ("P%d" % ci if ci < 7 else "T")
        kinds[k] = kind
        for side in (1, -1):
            y0 = -side * (0.15 + 0.35 * L["depth"])
            Wp = np.array([wpt(x, y) for x, y in P])
            t = np.linspace(0, 1, len(P))
            splay = 0 if kind == "S" else 0.45 * min(1, Lpx / 40) * t ** 1.3
            Wp[:, 1] = y0 - side * splay
            if par_k is not None:
                Yp = np.concatenate([q[2] for q in placed[(par_k, side)]])
                Wp[:, 1] = Yp[pidx] - side * splay
            segs = []
            for si in range(nseg):
                a, b_ = cuts[si], cuts[si + 1]
                if b_ - a < 1:
                    b_ = a + 1
                pts, rr = Wp[a:b_ + 1], R[a:b_ + 1]
                if len(pts) < 2:
                    continue
                if par_k is not None:
                    parent = placed[(par_k, side)][par_seg][1] if si == 0 else segs[-1][1]
                elif si == 0:
                    parent = nodes[CHAIN[chain_index(bx)]]
                else:
                    parent = segs[-1][1]
                ycol = pts[:, 1].copy()
                if par_k is None and si == 0:
                    # root outside the body surface? grow a stub from just inside it
                    loc, nor, _, d = body_bvh(parent).find_nearest(Vector(pts[0]))
                    if loc is not None and (Vector(pts[0]) - loc).dot(nor) > 0 and d > 0.01:
                        inner = np.array(loc - nor * 0.05)
                        n = max(2, int(np.ceil((d + 0.05) / 0.05)))
                        stub = np.linspace(inner, pts[0], n + 1)[:-1]
                        pts = np.vstack([stub, pts])
                        rr = np.concatenate([np.full(len(stub), rr[0]), rr])
                piv = Vector(pts[0])
                bmh = tube_bm(pts, np.maximum(rr, 0.012))
                ob = make(f"L_{kind}_{k}_{side}_{si}", [bmh], piv, parent, 1.0)
                segs.append((P[a:b_ + 1], ob, ycol))
            placed[(k, side)] = segs
    print("limbs", len(LIMBS), "kinds", {v: list(kinds.values()).count(v) for v in set(kinds.values())})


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
