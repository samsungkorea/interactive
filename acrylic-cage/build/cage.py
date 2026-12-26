"""Acrylic cage, 40 x 30 x 20 cm outside, put together in Blender from 5 mm sheet as a real one is.
Units mm; front at -y. The lid is its own object, turning about its hinges."""
import bpy, bmesh, math, os, sys
from mathutils import Matrix, Vector
W, D, H, T = 400, 300, 200, 5
bpy.ops.wm.read_factory_settings(use_empty=True); sc = bpy.context.scene; col = sc.collection

def material(name, rgb, alpha=1, rough=.05, metal=0):
    m = bpy.data.materials.new(name); m.use_nodes = True; p = m.node_tree.nodes['Principled BSDF']; p.inputs['Base Color'].default_value = (*rgb, 1); p.inputs['Alpha'].default_value = alpha
    p.inputs['Roughness'].default_value = rough; p.inputs['Metallic'].default_value = metal; p.inputs['IOR'].default_value = 1.49; m.use_backface_culling = True
    if alpha < 1: m.surface_render_method = 'BLENDED'
    return m
SHEET, EDGE, STEEL = material('acrylic', (.70, .82, .84), .05), material('acrylic_edge', (.36, .56, .58), .42), material('steel', (.62, .63, .64), 1, .28, 1)

def obj(name, bm, mats):
    me = bpy.data.meshes.new(name); bm.to_mesh(me); bm.free(); o = bpy.data.objects.new(name, me); col.objects.link(o)
    for m in mats: me.materials.append(m)
    return o
def box(x0, x1, y0, y1, z0, z1):
    bm = bmesh.new(); bmesh.ops.create_cube(bm, size=1, matrix=Matrix.Translation(((x0 + x1) / 2, (y0 + y1) / 2, (z0 + z1) / 2)) @ Matrix.Diagonal((x1 - x0, y1 - y0, z1 - z0, 1))); return bm
def rods(places, r, l, axis, seg=28):
    bm = bmesh.new(); R = {'x': Matrix.Rotation(math.pi / 2, 4, 'Y'), 'y': Matrix.Rotation(math.pi / 2, 4, 'X'), 'z': Matrix()}[axis]
    for p in places: bmesh.ops.create_cone(bm, cap_ends=True, segments=seg, radius1=r, radius2=r, depth=l, matrix=Matrix.Translation(p) @ R)
    return bm
def use(o, kind, **k):
    m = o.modifiers.new(kind, kind)
    for a, v in k.items(): setattr(m, a, v)
    bpy.context.view_layer.objects.active = o; bpy.ops.object.modifier_apply(modifier=m.name)
    for i in reversed(range(len(o.data.materials))):         # a cutter leaves an empty slot behind
        if o.data.materials[i] is None: o.data.materials.pop(index=i)
def finish(o, bevel=.35, seg=2):
    use(o, 'BEVEL', width=bevel, segments=seg, limit_method='ANGLE', angle_limit=math.radians(40)); o.data.shade_smooth(); o.data.set_sharp_from_angle(angle=math.radians(50)); use(o, 'WEIGHTED_NORMAL', weight=100, keep_sharp=True); return o
R0 = 24                                                             # outer corner radius
def ring(hx, hy, r, seg=14):
    return [(sx * (hx - r) + r * math.cos(a), sy * (hy - r) + r * math.sin(a)) for q, (sx, sy) in enumerate(((1, 1), (-1, 1), (-1, -1), (1, -1))) for a in [(q + i / seg) * math.pi / 2 for i in range(seg + 1)]]
def prism(loop, z0, z1, hollow=None, turn=Matrix()):
    bm = bmesh.new(); L = [[bm.verts.new((x, y, z)) for x, y in l] for l in ([loop] + ([hollow] if hollow else [])) for z in (z0, z1)]; n = len(loop)
    for k in range(n):
        m = (k + 1) % n; bm.faces.new((L[0][k], L[0][m], L[1][m], L[1][k]))
        if hollow: bm.faces.new((L[2][m], L[2][k], L[3][k], L[3][m])); bm.faces.new((L[1][k], L[1][m], L[3][m], L[3][k])); bm.faces.new((L[0][m], L[0][k], L[2][k], L[2][m]))
    if not hollow: bm.faces.new(L[1]); bm.faces.new(L[0][::-1])
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces); bm.transform(turn); return bm
def cut(o, bm): c = obj('c', bm, []); use(o, 'BOOLEAN', object=c, operation='DIFFERENCE', solver='EXACT'); bpy.data.objects.remove(c)
def depth(x, y): qx, qy = abs(x) - W / 2 + R0, abs(y) - D / 2 + R0; return math.hypot(max(qx, 0), max(qy, 0)) + min(max(qx, qy), 0) - R0

w, d = W / 2, D / 2
def slab(name, z0, z1):
    o = finish(obj(name, prism(ring(w, d, R0), z0, z1), [SHEET, EDGE]), .5, 3)
    for p in o.data.polygons: p.material_index = 0 if abs(p.normal.z) > .999 else 1
    return o
slab('bottom', 0, T)
# one sheet bent round four corners, with a row of slots at each end for air
wall = obj('wall', prism(ring(w, d, R0), T, H - T, hollow=ring(w - T, d - T, R0 - T)), [SHEET, EDGE])
side = Matrix.Translation((0, 0, 148)) @ Matrix.Rotation(math.pi / 2, 4, 'Z') @ Matrix.Rotation(math.pi / 2, 4, 'X')
slots = bmesh.new()
for k in range(-6, 7):
    p = prism([(x + k * 14, y) for x, y in ring(2.2, 17, 2.2, 6)], -w - 9, w + 9, turn=side); me = bpy.data.meshes.new('t'); p.to_mesh(me); slots.from_mesh(me)
cut(wall, slots); finish(wall, .5, 3)
for p in wall.data.polygons:
    c = p.center; e = depth(c.x, c.y); p.material_index = 0 if abs(p.normal.z) < .01 and min(abs(e), abs(e + T)) < .12 else 1
# --- lid: knob, clear hinges on a steel pin, small magnets let into the front edge
lid = slab('lid', H - T, H); on_lid = []
prof = [(0, 0), (6, 0), (5.6, 3.5), (8.5, 6.5), (10, 9.2), (9.6, 11.6), (7.6, 13), (0, 13.6)]; bm = bmesh.new(); vs = [bm.verts.new((r, 0, z)) for r, z in prof]; es = [bm.edges.new(e) for e in zip(vs, vs[1:])]
bmesh.ops.spin(bm, geom=vs + es, cent=(0, 0, 0), axis=(0, 0, 1), angle=2 * math.pi, steps=48); bmesh.ops.remove_doubles(bm, verts=bm.verts, dist=.01); bmesh.ops.recalc_face_normals(bm, faces=bm.faces); bmesh.ops.translate(bm, verts=bm.verts, vec=(0, -d + 26, H))
k = obj('knob', bm, [EDGE]); finish(k, .6, 3); on_lid.append(k)
AX = Vector((0, d + 2.6, H - T)); RK = 2.6
for i, x in enumerate((-110, 110)):
    for n, qs, top in (('hinge_lid', (-13, 0, 13), True), ('hinge_wall', (-6.5, 6.5), False)):
        bm = rods([(x + q, AX.y, AX.z) for q in qs], RK, 6.3, 'x', 28); me = bpy.data.meshes.new('t'); bm.to_mesh(me); bm.free(); o = obj(f'{n}_{i}', bmesh.new(), [EDGE]); o.data = me; me.materials.append(EDGE); finish(o, .3)
        a = finish(obj('p', box(x - 16.2, x + 16.2, d - .1, d + 1.6, *((AX.z + 1.2, H - .8) if top else (AX.z - 13, AX.z - 1.2))), [EDGE]), .4)
        with bpy.context.temp_override(active_object=o, selected_editable_objects=[o, a]): bpy.ops.object.join()
        if top: on_lid.append(o)
    finish(obj(f'pin_{i}', rods([(x, AX.y, AX.z)], .8, 33.5, 'x', 16), [STEEL]), .15)
for i, x in enumerate((-150, 150)):
    finish(obj(f'magnet_wall_{i}', rods([(x, -d + T / 2, H - T - 1.7)], 1.7, 3, 'z', 24), [STEEL]), .15); on_lid.append(finish(obj(f'magnet_lid_{i}', rods([(x, -d + T / 2, H - T + 1.7)], 1.7, 3, 'z', 24), [STEEL]), .15))
# the lid turns about the hinge pins
lid.data.transform(Matrix.Translation(-AX)); lid.location = AX
for o in on_lid: o.data.transform(Matrix.Translation(-AX)); o.parent = lid
S = .001
for o in sc.objects: o.data.transform(Matrix.Scale(S, 4)); o.location *= S
bpy.context.view_layer.update()
P = [o.matrix_world @ v.co for o in sc.objects if any(m.name == 'acrylic' for m in o.data.materials) for v in o.data.vertices]
print('sheets measure', [round((max(p[i] for p in P) - min(p[i] for p in P)) * 100, 3) for i in range(3)], 'cm')
lid.rotation_euler.x = 0; act = 'open'
for f, a in ((1, 0), (12, -38), (24, -78), (36, -102), (42, -105)): lid.rotation_euler.x = math.radians(a); lid.keyframe_insert('rotation_euler', index=0, frame=f)
lid.animation_data.action.name = 'open'; sc.frame_end = 42; sc.frame_set(1)
bpy.ops.export_scene.gltf(filepath=sys.argv[-1], export_format='GLB', export_animations=True, export_apply=True)
print('tris', sum(len(p.vertices) - 2 for o in sc.objects for p in o.data.polygons), 'parts', len(sc.objects), os.path.getsize(sys.argv[-1]) // 1024, 'KB')
