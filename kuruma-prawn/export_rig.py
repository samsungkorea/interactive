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
        top = max(b.verts, key=lambda v: v.co.z).co.copy()
        par = CHAIN[chain_index(top.x)]
        _, i, side = n.split("_")
        name = f"Leg_{i}_{side}" if par == "Body" else f"Pleo{par[-1] if par.startswith('Seg') else 'T'}_{i}_{side}"
        apps.append((name, b, top, par))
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


nodes = {}
prev = None
for n in CHAIN:
    nodes[n] = make(n, parts[n], pivots[n], prev, 1.0)
    prev = nodes[n]
for name, b, base, par in apps:
    make(name, [b], base, nodes[par], 1.0)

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
