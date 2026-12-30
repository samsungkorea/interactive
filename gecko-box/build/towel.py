"""Kitchen towel laid on the box's floor: two embossed sheets, lying flat under what stands on them and a little loose elsewhere. cm, seen from above: x right, y to the back."""
import bpy, json, math, os, sys
import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter
ROOT, OUT = os.path.abspath(sys.argv[-2]), os.path.abspath(sys.argv[-1]); PLACE = json.load(open(os.path.dirname(os.path.abspath(__file__)) + '/place.json'))
bpy.ops.wm.read_factory_settings(use_empty=True); sc = bpy.context.scene; TMP = os.path.dirname(OUT) + '/'; FLOOR = .5; TILE = 2.8
# --- embossing: rounded dimples in staggered rows, paper grain between
n = 512; g = np.random.default_rng(3); y, x = np.mgrid[0:n, 0:n] / n * 8; d = np.minimum(np.hypot((x + .5) % 1 - .5, ((y + .5) % 1 - .5)), np.hypot(x % 1 - .5, y % 1 - .5)); dim = 1 / (1 + np.exp((d - .25) / .035))
grain = gaussian_filter(g.normal(size=(n, n)), 1.3, mode='wrap'); grain /= grain.std(); h = -dim * 7 + grain * .35
dx = (np.roll(h, -1, 1) - np.roll(h, 1, 1)) / 2; dy = (np.roll(h, -1, 0) - np.roll(h, 1, 0)) / 2; N = np.dstack([-dx, dy, np.ones_like(h) * 1.6]); N /= np.linalg.norm(N, axis=2, keepdims=True); Image.fromarray(((N * .5 + .5) * 255).astype('u1')).save(TMP + 'towel_normal.jpg', quality=88)
c = 240 - 13 * dim + grain * 1.3; Image.fromarray(np.clip(np.dstack([c, c - 1, c - 4]), 0, 255).astype('u1')).save(TMP + 'towel.jpg', quality=88)
# --- sheets
def waves(seed, m, lo, hi): r = np.random.default_rng(seed); K = [(2 * math.pi / r.uniform(lo, hi), r.uniform(0, 6.28), r.uniform(0, 6.28)) for _ in range(m)]; return lambda x, y: sum(np.sin(k * (x * math.cos(a) + y * math.sin(a)) + p) for k, a, p in K) / math.sqrt(m / 2)
smooth = lambda a, b, v: (lambda t: t * t * (3 - 2 * t))(np.clip((v - a) / (b - a), 0, 1)); w1, w2 = waves(5, 6, 5, 12), waves(6, 6, 9, 20)
def free(x, y):
    """0 where something stands on the sheet, 1 well away from it"""
    f = np.ones_like(x)
    for p in PLACE.values():
        if 'foot' not in p: continue
        X, Y = x - p['at'][0], y + p['at'][1]
        if len(p['foot']) == 1: q = np.hypot(X, Y) - p['foot'][0]
        else: a, b = np.abs(X) - p['foot'][0], np.abs(Y) - p['foot'][1]; q = np.hypot(np.maximum(a, 0), np.maximum(b, 0)) + np.minimum(np.maximum(a, b), 0)
        f = np.minimum(f, smooth(.2, 3.2, q))
    return f
base = lambda x, y: free(x, y) * .11 * np.clip(w1(x, y) + .5, 0, 3)
HX, HY = 19.42, 14.42; seam, lap = -3.6, 1.1
def sheet(name, x0, x1, over):
    nx, ny = int((x1 - x0) / .28), int(2 * HY / .28); u, v = np.meshgrid(np.linspace(0, 1, nx), np.linspace(0, 1, ny)); X = x0 + (x1 - x0) * u; Y = -HY + 2 * HY * v
    # cut edges are not dead straight
    X = X + (.05 * np.sin(Y * .7 + x0) + .03 * np.sin(Y * 2.1)) * (((1 - u) ** 12) * (x0 > -19) + (u ** 12) * (x1 < 19)); Y = Y - .12 * v ** 14 * (1 + np.sin(X * .45 + x0)) + .12 * (1 - v) ** 14 * (1 + np.sin(X * .5 + 2 + x0))
    Z = FLOOR + .012 + base(X, Y)
    if over: Z = Z + .05 * (1 - smooth(seam + lap, seam + lap + 1.4, X)) + .10 * (1 - smooth(seam, seam + 1.2, X)) * np.clip(w2(X, Y), 0, 2)
    e = np.minimum(HX - np.abs(X), HY - np.abs(Y)); Z = Z + free(X, Y) * .13 * (1 - smooth(0, 1.1, e)) * np.clip(w2(X * 1.3, Y * 1.3) + .2, 0, 2) * (np.abs(X) > 5)
    T = np.dstack([X, Y, Z + .03]).reshape(-1, 3); B = np.dstack([X, Y, Z]).reshape(-1, 3); k = nx * ny; i = np.arange(k).reshape(ny, nx); q = np.dstack([i[:-1, :-1], i[:-1, 1:], i[1:, 1:], i[1:, :-1]]).reshape(-1, 4); F = q.tolist() + (q[:, ::-1] + k).tolist()
    b = np.r_[i[0], i[1:, -1], i[-1, -2::-1], i[-2:0:-1, 0]]; F += [(int(p), int(p) + k, int(r) + k, int(r)) for p, r in zip(b, np.roll(b, -1))]
    V = np.r_[T, B]; me = bpy.data.meshes.new(name); me.from_pydata((V * .01).tolist(), [], F); li = np.array([a for f in F for a in f]); me.uv_layers.new(name='uv').data.foreach_set('uv', (V[li, :2] / TILE).astype('f4').ravel())
    a = V[li, :2] / [2 * HX + .4, 2 * HY + .4] + .5; a[:, 1] = a[:, 1] * .74; a = a.astype('f4'); me.uv_layers.new(name='ao').data.foreach_set('uv', a.ravel()); me.shade_smooth(); o = bpy.data.objects.new(name, me); sc.collection.objects.link(o); return o
A, Bs = sheet('towel_1', -HX, seam + lap, False), sheet('towel_2', seam, HX, True)
m = bpy.data.materials.new('towel'); m.use_nodes = True; nt = m.node_tree; p = nt.nodes['Principled BSDF']; p.inputs['Roughness'].default_value = .95
def tex(f, uv, data): t = nt.nodes.new('ShaderNodeTexImage'); t.image = f if not isinstance(f, str) else bpy.data.images.load(f); u = nt.nodes.new('ShaderNodeUVMap'); u.uv_map = uv; nt.links.new(u.outputs[0], t.inputs[0]); (data and setattr(t.image.colorspace_settings, 'name', 'Non-Color')); return t
nt.links.new(tex(TMP + 'towel.jpg', 'uv', False).outputs[0], p.inputs['Base Color']); nm = nt.nodes.new('ShaderNodeNormalMap'); nm.uv_map = 'uv'; nt.links.new(tex(TMP + 'towel_normal.jpg', 'uv', True).outputs[0], nm.inputs['Color']); nt.links.new(nm.outputs[0], p.inputs['Normal'])
for o in (A, Bs): o.data.materials.append(m)
# --- the shade things cast where they stand
from mathutils import Matrix
for p_ in PLACE.values():
    if 'foot' not in p_: continue
    had = set(bpy.data.objects); bpy.ops.import_scene.gltf(filepath=ROOT + '/' + p_['file']); W = Matrix.Translation((p_['at'][0] * .01, -p_['at'][1] * .01, p_['y'] * .01)) @ Matrix.Rotation(math.radians(p_['turn']), 4, 'Z')
    for o in set(bpy.data.objects) - had: o.matrix_world = W @ o.matrix_world
sc.render.engine = 'CYCLES'; sc.cycles.samples = 96; sc.cycles.use_denoising = False; w = bpy.data.worlds.new('w'); sc.world = w; w.light_settings.distance = .05; im = bpy.data.images.new('towel_ao', 1024, 1024, is_data=True); t = tex(im, 'ao', True); nt.nodes.active = t
# only the upper faces: the lower ones share the same place in the picture
for o in (A, Bs): bpy.ops.object.select_all(action='DESELECT'); o.select_set(True); bpy.context.view_layer.objects.active = o
stack = []
for o in (A, Bs):
    k = len(o.data.polygons); up = o.copy(); up.data = o.data.copy(); sc.collection.objects.link(up); import bmesh; b = bmesh.new(); b.from_mesh(up.data); bmesh.ops.delete(b, geom=[f for f in b.faces if f.normal.z < .3], context='FACES'); b.to_mesh(up.data); b.free(); o.hide_render = True; stack.append(up); up.data.uv_layers.active = up.data.uv_layers['ao']
bpy.ops.object.select_all(action='DESELECT'); [o.select_set(True) for o in stack]; bpy.context.view_layer.objects.active = stack[0]
im.generated_color = (1, 1, 1, 1); bpy.ops.object.bake(type='AO', margin=6, use_clear=True)
q = np.empty(1024 * 1024 * 4, 'f4'); im.pixels.foreach_get(q); q = q.reshape(1024, 1024, 4); q[..., :3] = gaussian_filter(q[..., 0], 1.6)[..., None]; q[..., 3] = 1; im.pixels.foreach_set(q.ravel()); im.update()
gr = bpy.data.node_groups.new('glTF Material Output', 'ShaderNodeTree'); gr.interface.new_socket('Occlusion', in_out='INPUT', socket_type='NodeSocketFloat'); gn = nt.nodes.new('ShaderNodeGroup'); gn.node_tree = gr; nt.links.new(t.outputs[0], gn.inputs[0])
bpy.ops.object.select_all(action='DESELECT'); A.select_set(True); Bs.select_set(True); bpy.ops.export_scene.gltf(filepath=OUT, export_format='GLB', use_selection=True, export_image_format='JPEG', export_image_quality=88)
print('towel', os.path.getsize(OUT) // 1024, 'KB')
