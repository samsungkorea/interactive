"""Humid hide: a clear food tub with a see-through navy snap lid that has a round way in. Units mm, front at -y, lid's rim at z=0 while building.
Proportions solved from the photograph (camera fitted to the lid's corners, the hole and the tub's floor); absolute size judged from the thumb."""
import bpy, bmesh, math, os, sys
import numpy as np
from mathutils import Matrix, Vector
OUT = os.path.abspath(sys.argv[-1]); W, D, H, R = 175, 131, 60, 17; HOLE = (.178 * W, 0, .136 * W)
bpy.ops.wm.read_factory_settings(use_empty=True); sc = bpy.context.scene

def ring(inset, z, tab=0.):
    """the outline drawn in by `inset`; `tab` pushes out the corner one lifts the lid by"""
    hx, hy, r = W / 2 - inset, D / 2 - inset, max(R - inset, 1.2); P = []
    for q, (sx, sy) in enumerate(((1, 1), (-1, 1), (-1, -1), (1, -1))):
        c = (sx * (hx - r), sy * (hy - r)); P += [(c[0] + r * math.cos(a), c[1] + r * math.sin(a)) for a in [(q + i / 14) * math.pi / 2 for i in range(15)]]
        n = ((-1, 1), (-1, -1), (1, -1), (1, 1))[q]; m = (n[0] * (hx - r), n[1] * (hy - r)); a = (q + 1) * math.pi / 2; e, f = P[-1], (m[0] + r * math.cos(a), m[1] + r * math.sin(a))
        P += [(e[0] + (f[0] - e[0]) * k / 16, e[1] + (f[1] - e[1]) * k / 16) for k in range(1, 16)]
    if tab:
        k = Vector((-W / 2 + R * .3, -D / 2 + R * .3)); u = Vector((-.7071, -.7071)); Q = []
        for x, y in P: g = max(0, 1 - ((Vector((x, y)) - k).length / 27) ** 2) ** 2; Q.append((x + u.x * tab * g, y + u.y * tab * g))
        P = Q
    return [Vector((x, y, z)) for x, y in P]
def rounded(poly):
    """profile corners (inset, z, radius) turned into arcs"""
    out = []
    for i, (x, z, r) in enumerate(poly):
        p = Vector((x, z))
        if r == 0 or i in (0, len(poly) - 1): out.append(p); continue
        a, b = Vector(poly[i - 1][:2]) - p, Vector(poly[i + 1][:2]) - p; th = a.angle(b); t = min(r / math.tan(th / 2), a.length * .48, b.length * .48); r = t * math.tan(th / 2); a.normalize(); b.normalize(); c = p + (a + b).normalized() * (r / math.sin(th / 2)); v0, v1 = p + a * t - c, p + b * t - c; w = v0.angle_signed(v1)
        for k in range(6): s = -w * k / 5; out.append(c + Vector((v0.x * math.cos(s) - v0.y * math.sin(s), v0.x * math.sin(s) + v0.y * math.cos(s))))
    return out
def loft(bm, prof, tab=lambda p: 0):
    L = [[bm.verts.new(v) for v in ring(p.x, p.y, tab(p))] for p in prof]
    for a, b in zip(L, L[1:]):
        for i in range(len(a)): j = (i + 1) % len(a); bm.faces.new((a[i], a[j], b[j], b[i]))
    return L
def edges(bm, l): return [bm.edges.get((l[i], l[(i + 1) % len(l)])) for i in range(len(l))]
def plastic(name, rgb, alpha, rough):
    m = bpy.data.materials.new(name); m.use_nodes = True; p = m.node_tree.nodes['Principled BSDF']; p.inputs['Base Color'].default_value = (*[(c / 255) ** 2.2 for c in rgb], 1); p.inputs['Roughness'].default_value = rough; p.inputs['Alpha'].default_value = alpha; m.surface_render_method = 'BLENDED'; return m
def finish(name, bm, mat):
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    bm.faces.sort(key=lambda f: f.normal.dot(f.calc_center_median() - Vector((0, 0, -H / 2))) > 0)      # see-through: faces that look inwards are drawn first
    me = bpy.data.meshes.new(name); bm.to_mesh(me); bm.free(); o = bpy.data.objects.new(name, me); sc.collection.objects.link(o); me.materials.append(mat); bpy.context.view_layer.objects.active = o
    me.shade_smooth(); me.set_sharp_from_angle(angle=math.radians(38)); m = o.modifiers.new('n', 'WEIGHTED_NORMAL'); m.keep_sharp = True; m.weight = 100; bpy.ops.object.modifier_apply(modifier='n'); return o

# --- lid, once round from the panel's top over the rim to the panel's underside
P = 5.2; top = rounded([(16, -P, 0), (11.9, -P, 1.5), (11.2, 0, 1.3), (1.0, 0, 2.4), (.6, -3.9, .3), (-.4, -4.1, .25), (-.4, -5.3, .3), (1.6, -5.3, .3), (2.2, -1.5, 1.2), (9.9, -1.5, .8), (10.3, -P - 1.3, .8), (16, -P - 1.3, 0)])
bm = bmesh.new(); L = loft(bm, top, lambda p: 4.6 if p.y < -4 else 0)
hx, hy, hr = HOLE; circ = lambda r, z: [bm.verts.new((hx + r * math.cos(a), hy + r * math.sin(a), z)) for a in np.linspace(0, 2 * math.pi, 97)[:-1]]
C = [circ(hr + .35, -P), circ(hr + .1, -P - .1), circ(hr, -P - .35), circ(hr, -P - .95), circ(hr + .1, -P - 1.2), circ(hr + .35, -P - 1.3)]
for a, b in zip(C, C[1:]):
    for i in range(96): j = (i + 1) % 96; bm.faces.new((a[i], a[j], b[j], b[i]))
bm.edges.ensure_lookup_table()
# the panel: a shallow ring and the gate mark left by the mould near its middle, then flat to the hole
gate = [[bm.verts.new((-15.5 + r * math.cos(a), 1.8 + r * math.sin(a), -P + z)) for a in np.linspace(0, 2 * math.pi, 33)[:-1]] for r, z in ((3.4, 0), (3.0, -.28), (1.9, -.32), (1.5, .05), (1.1, .32), (.5, .36))]
for a, b in zip(gate, gate[1:]):
    for i in range(32): j = (i + 1) % 32; bm.faces.new((a[i], a[j], b[j], b[i]))
bm.faces.new(gate[-1])
bmesh.ops.triangle_fill(bm, use_beauty=True, use_dissolve=False, edges=edges(bm, L[0]) + edges(bm, C[0]) + edges(bm, gate[0]), normal=(0, 0, 1))
bmesh.ops.triangle_fill(bm, use_beauty=True, use_dissolve=False, edges=edges(bm, L[-1]) + edges(bm, C[-1]), normal=(0, 0, -1))
lid = finish('lid', bm, plastic('navy', (5, 24, 62), .71, .33))
# --- tub: drawn in towards the floor, rolled rim hidden under the lid
bm = bmesh.new(); T = loft(bm, rounded([(24, -H + .7, 0), (20.5, -H + .7, .4), (19.8, -H, .4), (13.8, -H, 5.5), (8.5, -3.1, .5), (3.3, -3.1, .5), (3.3, -1.7, .6), (9.4, -1.7, .7), (9.7, -4, 1), (15.1, -H + 1.3, 5), (24, -H + 1.3, 0)]))
bm.faces.new(T[0]); bm.faces.new(T[-1][::-1]); tub = finish('tub', bm, plastic('white', (226, 235, 243), .3, .34))
for o in (lid, tub): o.data.transform(Matrix.Translation((0, 0, H))); o.data.transform(Matrix.Scale(.001, 4))
for o in (lid, tub):
    b = bmesh.new(); b.from_mesh(o.data); n = sum(not e.is_manifold for e in b.edges); b.free()
    assert n == 0, f'{o.name} is not closed: {n} open edges'
# --- soft shade baked for each part and for the floor
sc.render.engine = 'CYCLES'; sc.cycles.use_denoising = False; w = bpy.data.worlds.new('w'); sc.world = w; w.light_settings.distance = .15
def bake(o, n, samples):
    im = bpy.data.images.new(o.name + '_ao', n, n, is_data=True); nt = o.data.materials[0].node_tree; t = nt.nodes.new('ShaderNodeTexImage'); t.image = im; nt.nodes.active = t; sc.cycles.samples = samples
    bpy.ops.object.select_all(action='DESELECT'); o.select_set(True); bpy.context.view_layer.objects.active = o; bpy.ops.object.bake(type='AO', margin=8); return im, t, nt
gr = bpy.data.node_groups.new('glTF Material Output', 'ShaderNodeTree'); gr.interface.new_socket('Occlusion', in_out='INPUT', socket_type='NodeSocketFloat')
from scipy.ndimage import gaussian_filter
def soften(im, s): n = im.size[0]; q = np.empty(n * n * 4, 'f4'); im.pixels.foreach_get(q); q = q.reshape(n, n, 4); q[..., :3] = gaussian_filter(q[..., 0], s, mode='nearest')[..., None]; im.pixels.foreach_set(q.ravel()); im.update()
for o, other in ((lid, tub), (tub, lid)):
    bpy.ops.object.select_all(action='DESELECT'); o.select_set(True); bpy.context.view_layer.objects.active = o; bpy.ops.object.mode_set(mode='EDIT'); bpy.ops.mesh.select_all(action='SELECT'); bpy.ops.uv.smart_project(angle_limit=math.radians(50), island_margin=.006); bpy.ops.object.mode_set(mode='OBJECT')
    other.hide_render = True; im, t, nt = bake(o, 1024, 128); other.hide_render = False; soften(im, .8); g = nt.nodes.new('ShaderNodeGroup'); g.node_tree = gr; nt.links.new(t.outputs[0], g.inputs[0])
bpy.ops.mesh.primitive_plane_add(size=.36); fl = bpy.context.object; fl.name = 'floor'; m = bpy.data.materials.new('f'); m.use_nodes = True; fl.data.materials.append(m); im, _, _ = bake(fl, 512, 128); soften(im, 3)
im.filepath_raw = os.path.dirname(OUT) + '/textures/ground.jpg'; im.file_format = 'JPEG'; im.save(quality=90); bpy.data.objects.remove(fl)
# --- coco peat, 40 % of the depth inside
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import peat
FLOOR, LIP = 1.3, H - 1.7; LEVEL = FLOOR + .4 * (LIP - FLOOR)
inner = [p for p in rounded([(9.4, -1.7, .7), (9.7, -4, 1), (15.1, -H + 1.3, 5), (24, -H + 1.3, 0)]) if p.x < 23][::-1]; iz, ix = [p.y + H - FLOOR for p in inner], [p.x for p in inner]
parts = peat.build(lambda d: [v.to_2d() for v in ring(d, 0)], lambda z: np.interp(z, iz, ix), LEVEL - FLOOR - .25)
texc, texn = peat.textures(os.path.dirname(OUT) + '/textures'); mats = []
m = bpy.data.materials.new('peat'); m.use_nodes = True; nt = m.node_tree; p = nt.nodes['Principled BSDF']; p.inputs['Roughness'].default_value = .93; tc = nt.nodes.new('ShaderNodeTexImage'); tc.image = bpy.data.images.load(texc); nt.links.new(tc.outputs[0], p.inputs['Base Color'])
tn = nt.nodes.new('ShaderNodeTexImage'); tn.image = bpy.data.images.load(texn); tn.image.colorspace_settings.name = 'Non-Color'; nm = nt.nodes.new('ShaderNodeNormalMap'); nt.links.new(tn.outputs[0], nm.inputs['Color']); nt.links.new(nm.outputs[0], p.inputs['Normal'])
fm = plastic('coir', (98, 67, 44), 1, .85); extra = []
for name, (v, f, uv), mat in zip(('peat', 'crumbs', 'coir'), parts, (m, m, fm)):
    me = bpy.data.meshes.new(name); me.from_pydata(((np.asarray(v) + [0, 0, FLOOR + .25]) * .001).tolist(), [], f); me.materials.append(mat); me.shade_smooth()
    if uv: me.uv_layers.new(name='uv').data.foreach_set('uv', np.asarray(uv, 'f4').ravel())
    if name == 'peat': print('lid-height share of peat, mean:', round((v[v[:, 2] > 12][-6000:, 2].mean() + .25) / (LIP - FLOOR), 3))
    o = bpy.data.objects.new(name, me); sc.collection.objects.link(o); extra.append(o)
bpy.ops.wm.save_as_mainfile(filepath=os.environ.get('BLEND', '/tmp/hide.blend')); bpy.ops.object.select_all(action='SELECT')
bpy.ops.export_scene.gltf(filepath=OUT, export_format='GLB', export_image_format='JPEG', export_image_quality=90)
print('lid', [round(v * 100, 2) for v in lid.dimensions], 'tub', [round(v * 100, 2) for v in tub.dimensions], 'tris', sum(len(p.vertices) - 2 for o in [lid, tub] + extra for p in o.data.polygons), os.path.getsize(OUT) // 1024, 'KB')
