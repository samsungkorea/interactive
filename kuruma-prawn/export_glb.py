"""Export the photo-fitted prawn as a single textured GLB.

The colour in Blender comes from projecting the side photo along Y in world
space; glTF can't express that, so the projection is baked into a UV map.
"""
import os, sys, bpy, bmesh

HERE = os.path.dirname(os.path.abspath(__file__))
S = 0.04
OUT = sys.argv[-1] if sys.argv[-1].endswith(".glb") else os.path.join(HERE, "kuruma_prawn.glb")
RATIO = 0.5  # decimate ratio for web size

bpy.ops.wm.open_mainfile(filepath=os.path.join(HERE, "kuruma_prawn_real.blend"))
dg = bpy.context.evaluated_depsgraph_get()

bm = bmesh.new()
for o in list(bpy.context.scene.objects):
    if o.type != "MESH":
        continue
    me = bpy.data.meshes.new_from_object(o.evaluated_get(dg), depsgraph=dg)
    me.transform(o.matrix_world)
    bm.from_mesh(me)
    bpy.data.meshes.remove(me)

uv = bm.loops.layers.uv.verify()
for f in bm.faces:
    for l in f.loops:
        x, _, z = l.vert.co
        l[uv].uv = (x / (S * 600) + 0.5, z / (S * 209) + 1 - 50 / 209)

for o in list(bpy.data.objects):
    bpy.data.objects.remove(o)
mesh = bpy.data.meshes.new("KurumaPrawn")
bm.to_mesh(mesh)
bm.free()
for uvl in list(mesh.uv_layers)[1:]:
    mesh.uv_layers.remove(uvl)
for a in list(mesh.color_attributes):
    mesh.color_attributes.remove(a)
mesh.materials.clear()

ob = bpy.data.objects.new("KurumaPrawn", mesh)
bpy.context.scene.collection.objects.link(ob)
bpy.context.view_layer.objects.active = ob
ob.select_set(True)
if RATIO < 1:
    d = ob.modifiers.new("dec", "DECIMATE")
    d.ratio = RATIO
    bpy.ops.object.modifier_apply(modifier="dec")
bpy.ops.object.shade_smooth()

mat = bpy.data.materials.new("Shell")
mat.use_nodes = True
nt = mat.node_tree
bsdf = nt.nodes["Principled BSDF"]
bsdf.inputs["Roughness"].default_value = 0.4
tex = nt.nodes.new("ShaderNodeTexImage")
tex.image = bpy.data.images.load(os.path.join(HERE, "reference", "_photo_ext.png"))
tex.extension = "EXTEND"
nt.links.new(tex.outputs["Color"], bsdf.inputs["Base Color"])
mesh.materials.append(mat)

# centre on origin, Blender Z-up -> glTF Y-up handled by exporter
bpy.ops.object.origin_set(type="ORIGIN_GEOMETRY", center="BOUNDS")
ob.location = (0, 0, 0)

print("faces", len(mesh.polygons))
bpy.ops.export_scene.gltf(filepath=OUT, export_format="GLB", use_selection=True,
                          export_apply=True, export_yup=True)
print("wrote", OUT, os.path.getsize(OUT))
