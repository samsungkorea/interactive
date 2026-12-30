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
# PRAWN_BODY_RATIO < 1 writes a lighter body shell (used only for the many-prawn basket scene)
BODY_RATIO = float(os.environ.get("PRAWN_BODY_RATIO", "1"))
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


def tube_bm(P, R, ring=12, cap=4, flat=1.0):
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
        rv.append([b.verts.new(c + (math.cos(t) * Nn + math.sin(t) * Bn * flat) * r)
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
    """Anatomical appendages (anatomy.py): one node per podomere / ramus / flagellum piece.
    Each appendage gets its own outward swing so that nothing touches at rest."""
    import anatomy
    manifest = []
    worst = []
    cloud = []       # sample points per node (glTF local coords) for the motion check
    for side in (1, -1):
        placed, names = [], []       # (points (n,3), radii) of finished appendages on this side
        # the long antenna goes last: it sweeps back outside everything else
        for A in sorted(anatomy.appendages(side), key=lambda a: a["name"] == "antenna"):
            par = nodes[A["parent"]]
            bv = body_bvh(par)

            def bone_geo(B, s, geo=None):
                g = geo or B
                P = np.array(g["pts"], float)
                W = np.array(g["w"], float)
                Wp = np.array([wpt(x, y) for x, y in P])
                # leaning appendages: beyond the basal ramp (W = 1) every point keeps a fixed lane
                # coordinate q in a frame tilted outward by `lean`, so rotating the joints about
                # that frame's lane axis can never bring two different lanes together
                lean = np.radians(A.get("lean", 0.0))
                depth = A["y0"] + B.get("dy", 0.0) + W * ((A["spread"] + s) / np.cos(lean)
                                                          + np.tan(lean) * (wpt(0, A.get("zref", 100))[2] - Wp[:, 2]))
                Wp[:, 1] = -side * depth
                R = np.maximum(np.array(g["r"], float) * S, 0.012)
                if geo is None and B["parent"] < 0:
                    # sink the root into the body, straight back along the limb, so it is attached
                    dirv = Wp[0] - Wp[1]
                    dirv[1] = 0.0      # stay in the limb's own lane: never aim across the midline
                    dirv /= np.linalg.norm(dirv) + 1e-9
                    hit = bv.ray_cast(Vector(Wp[0]), Vector(dirv), 2.5)[0]
                    loc, _, _, d = bv.find_nearest(Vector(Wp[0]))
                    if hit is not None:
                        d = (hit - Vector(Wp[0])).length
                        inner = np.array(hit) + dirv * 0.06
                    elif loc is not None and d > 1e-4:
                        inner = np.array(loc) + (np.array(loc) - Wp[0]) / d * 0.06
                    else:
                        inner = None
                    if inner is not None:
                        n = max(1, int(np.ceil(d / 0.06)))
                        Wp = np.vstack([np.linspace(inner, Wp[0], n + 1)[:-1], Wp])
                        R = np.concatenate([np.full(n, R[0]), R])
                return Wp, R

            def samples(s, only=None):
                pts, rad = [], []
                for B in (A["bones"] if only is None else [only]):
                    flat = B.get("flat", 1.0)
                    for g in [None] + B.get("extra", []):
                        Wp, R = bone_geo(B, s, g)
                        for a in range(len(Wp) - 1):
                            n = max(2, int(np.linalg.norm(Wp[a + 1] - Wp[a]) / 0.04) + 1)
                            u = np.linspace(0, 1, n)[:, None]
                            c = Wp[a] + (Wp[a + 1] - Wp[a]) * u
                            r = R[a] + (R[a + 1] - R[a]) * u[:, 0]
                            if flat < 1:      # a blade: wide in the picture plane, thin in depth
                                tdir = Wp[a + 1] - Wp[a]
                                nrm = np.array([-tdir[2], 0.0, tdir[0]])
                                nrm /= np.linalg.norm(nrm) + 1e-9
                                for k in (-0.8, -0.4, 0.0, 0.4, 0.8):
                                    pts.append(c + nrm * (k * r)[:, None])
                                    rad.append(r * max(flat, 0.25))
                            else:
                                pts.append(c)
                                rad.append(r)
                return np.vstack(pts), np.concatenate(rad)

            best = (-1e9, 0.0, "")
            for s in np.arange(0.0, 1.2, 0.04):
                Q, QR = samples(s)
                c, who = 1e9, ""
                for (Q2, R2), nm in zip(placed, names):
                    d = np.linalg.norm(Q[:, None, :] - Q2[None, :, :], axis=2) - (QR[:, None] + R2[None, :])
                    if d.min() < c:
                        c, who = d.min(), nm
                if c > best[0]:
                    best = (c, s, who)
                if c >= 0.02:
                    break
            clear, s, who = best
            placed.append(samples(s))
            names.append(A["name"])
            worst.append((round(float(min(clear, 9)) / S, 2), A["name"], "vs " + who, side))
            obs = []
            for bi, B in enumerate(A["bones"]):
                Wp, R = bone_geo(B, s)
                parent = par if B["parent"] < 0 else obs[B["parent"]]
                bms = [tube_bm(Wp, R, flat=B.get("flat", 1.0))]
                for g in B.get("extra", []):
                    Wq, Rq = bone_geo(B, s, g)
                    bms.append(tube_bm(Wq, Rq))
                name = f"L_{A['kind']}_{A['id']}_{side}_{bi}"
                piv = Vector(Wp[0])
                obs.append(make(name, bms, piv, parent, 1.0))
                if A.get("lean"):
                    obs[-1]["lean"] = float(A["lean"])
                Q, QR = samples(s, B)
                Q = Q - np.array(piv)
                cloud.append(dict(node=name, p=np.round(np.stack([Q[:, 0], Q[:, 2], -Q[:, 1]], 1), 4).ravel().tolist(),
                                  r=np.round(QR, 4).tolist()))
                manifest.append(dict(node=name, appendage=A["name"], part=B["name"], side=side,
                                     parent=parent.name, r_cm=round(float(R[0]), 3)))
    json.dump(manifest, open(os.path.join(HERE, "reference", "anatomy_manifest.json"), "w"), indent=1)
    json.dump(cloud, open(os.path.join(HERE, "reference", "anatomy_samples.json"), "w"))
    worst.sort()
    print("appendage nodes", len(manifest), "smallest rest clearance (px):", worst[:4])


# Thoracic sternum: the underside of the cephalothorax that the mouthparts and legs
# grow from. The photo-fitted carapace shell stops at its lower rim, so add it here.
_st = [(98, 56, 5), (115, 65, 7.5), (130, 75, 9), (150, 84, 10), (170, 92, 10), (190, 98, 10),
       (210, 103, 9.5), (228, 107, 8.5), (244, 110, 7)]
_P = np.array([wpt(x, y) for x, y, _ in _st])
_sb = tube_bm(_P, np.array([r for *_, r in _st]) * S, ring=20, flat=1.6)
_want = parts["Body"][0].loops.layers.uv.active.name       # same UV layer as the shells, or it loses its colour
_have = _sb.loops.layers.uv.active
if _have.name != _want:
    _new = _sb.loops.layers.uv.new(_want)
    _have = _sb.loops.layers.uv[[l.name for l in _sb.loops.layers.uv if l.name != _want][0]]
    for f in _sb.faces:
        for l in f.loops:
            l[_new].uv = l[_have].uv
    _sb.loops.layers.uv.remove(_have)
parts["Body"].append(_sb)

nodes = {}
prev = None
for n in CHAIN:
    nodes[n] = make(n, parts[n], pivots[n], prev, BODY_RATIO)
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
                          export_animations=False, export_extras=True)
print("wrote", OUT, os.path.getsize(OUT))
