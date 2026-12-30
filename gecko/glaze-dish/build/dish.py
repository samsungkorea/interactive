"""Small sauce dish: rose lip, blue-grey pool, pale speckled middle. mm, standing on z=0, scaled to metres at the end."""
import bpy, math, os, sys
import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter
from mathutils import Matrix
OUT = os.path.abspath(sys.argv[-1]); TEX = os.path.dirname(OUT) + '/textures/'; R, H, A = 45., 20., 192
bpy.ops.wm.read_factory_settings(use_empty=True); sc = bpy.context.scene; rng = np.random.default_rng(4)

def curve(P, n):
    """smooth line through the points, evenly stepped"""
    P = np.array(P, float); Q = np.r_[[2 * P[0] - P[1]], P, [2 * P[-1] - P[-2]]]; o = []
    for a, b, c, d in zip(Q, Q[1:], Q[2:], Q[3:]):
        ta = np.linalg.norm(b - a) ** .5; tb = np.linalg.norm(c - b) ** .5; tc = np.linalg.norm(d - c) ** .5
        m1 = (c - b) + tb * ((b - a) / ta - (c - a) / (ta + tb)); m2 = (c - b) + tb * ((d - c) / tc - (d - b) / (tb + tc))
        for t in np.linspace(0, 1, 40)[:-1]: o.append((2 * t ** 3 - 3 * t ** 2 + 1) * b + (t ** 3 - 2 * t ** 2 + t) * m1 + (3 * t ** 2 - 2 * t ** 3) * c + (t ** 3 - t ** 2) * m2)
    o = np.array(o + [P[-1]]); s = np.r_[0, np.cumsum(np.hypot(*np.diff(o, axis=0).T))]; k = np.linspace(0, s[-1], n); return np.c_[np.interp(k, s, o[:, 0]), np.interp(k, s, o[:, 1])]
# (radius, height): the inside runs from the middle up and over the lip; the outside from there down to the foot and under
IN = curve([(0, 4.3), (7, 4.42), (14, 4.95), (21, 6.0), (29, 8.4), (36, 12.4), (41, 16.6), (43.3, 19.1), (44.1, 19.85), (44.75, 19.8), (45, 19.1), (44.7, 18.2)], 84)
OUTR = curve([(44.7, 18.2), (43, 16.1), (38.5, 11.4), (32, 6.6), (26.5, 3.7), (24.4, 2.6), (23.9, 1.3), (23.5, .25), (22.9, 0)], 54)
FOOT = curve([(22.9, 0), (21.7, 0)], 4); UNDER = curve([(21.7, 0), (21.1, .3), (20.6, 1.5), (19.6, 2.3), (12, 2.35), (0, 2.3)], 30)
th = np.linspace(0, 2 * math.pi, A, endpoint=False)
def lathe(name, P, mats):
    """hand-made: never quite round nor quite level. The texture is a disc, measured along the profile"""
    s = np.r_[0, np.cumsum(np.hypot(*np.diff(P, axis=0).T))]; pole = 0 if P[0, 0] < 1e-6 else -1 if P[-1, 0] < 1e-6 else None; q = s / s[-1] if pole != -1 else 1 - s / s[-1]
    V, F, U = [], [], []; row = {}
    for i, (r, z) in enumerate(P):
        if r < 1e-6: row[i] = [len(V)]; V.append((0, 0, z)); continue
        k = (r / R) ** 3; rr = r * (1 + k * (.006 * np.cos(2 * th + .7) + .0035 * np.cos(3 * th + 2) + .0014 * np.cos(9 * th))); zz = z + k * (z / H) * (.13 * np.cos(2 * th + 1.9) + .09 * np.cos(5 * th))
        row[i] = list(range(len(V), len(V) + A)); V += list(zip(rr * np.cos(th), rr * np.sin(th), zz))
    uv = lambda i, j: (.5 + .49 * q[i] * math.cos(j * 2 * math.pi / A), .5 + .49 * q[i] * math.sin(j * 2 * math.pi / A))
    for i in range(len(P) - 1):
        for j in range(A):
            k = (j + 1) % A; a, b = row[i], row[i + 1]
            f = [(a[0], i, j), (b[j], i + 1, j), (b[k], i + 1, k)] if len(a) == 1 else [(a[j], i, j), (b[0], i + 1, j), (a[k], i, k)] if len(b) == 1 else [(a[j], i, j), (b[j], i + 1, j), (b[k], i + 1, k), (a[k], i, k)]
            F.append([v for v, _, _ in f]); U += [uv(i_, j_) for _, i_, j_ in f]
    me = bpy.data.meshes.new(name); me.from_pydata(V, [], F); me.uv_layers.new(name='uv').data.foreach_set('uv', np.array(U, 'f4').ravel()); me.materials.append(mats); me.shade_smooth(); o = bpy.data.objects.new(name, me); sc.collection.objects.link(o); return o, q

def noise(n, s, seed): a = gaussian_filter(np.random.default_rng(seed).normal(size=(n, n)).astype('f4'), s, mode='wrap'); return a / a.std()
def ramp(x, stops): x0 = [s[0] for s in stops]; return np.dstack([np.interp(x, x0, [s[1][i] for s in stops]) for i in range(3)])
smooth = lambda a, b, x: (lambda t: t * t * (3 - 2 * t))(np.clip((x - a) / (b - a), 0, 1))
def polar(n): y, x = np.mgrid[0:n, 0:n]; x = (x + .5) / n - .5; y = .5 - (y + .5) / n; return np.hypot(x, y) / .49, np.arctan2(y, x)
def rays(t, seed, m, lo, hi): g = np.random.default_rng(seed); return sum(np.sin(int(g.integers(lo, hi)) * t + g.uniform(0, 6.28)) for _ in range(m)) / math.sqrt(m / 2)
def glaze_in(n, q):
    d, t = polar(n); r = np.interp(d, q, np.where(np.arange(len(q)) > IN[:, 0].argmax(), 2 * R - IN[:, 0], IN[:, 0])) / R      # radius seen from above; past 1 = over the lip
    w = r + .019 * rays(t, 1, 5, 1, 5) * smooth(.2, .5, r) * (1 - smooth(.72, .92, r)) + .012 * noise(n, n / 60, 2) * (1 - smooth(.9, .95, r)) + .0035 * rays(t, 3, 14, 14, 70) * smooth(.75, .88, r) * (1 - smooth(.93, .955, r))
    C = ramp(w, [(0, (222, 215, 212)), (.38, (218, 212, 209)), (.50, (200, 203, 202)), (.60, (166, 185, 189)), (.70, (149, 169, 174)), (.78, (147, 167, 171)), (.835, (178, 189, 186)), (.875, (212, 204, 202)), (.90, (212, 188, 197)), (.932, (198, 142, 156)), (.955, (172, 94, 92)), (.975, (174, 86, 74)), (1.02, (178, 92, 78)), (1.1, (196, 110, 94))])
    # the pool is uneven: drifts of blue, pale gaps
    pool = smooth(.42, .6, w) * (1 - smooth(.8, .88, w)); C += (pool * np.clip(noise(n, n / 45, 5), -2, 2))[..., None] * np.array([-9, -5, -4]) + (pool * noise(n, n / 150, 6))[..., None] * np.array([-4, -3, -2])
    # speckle: small blue flecks, close together in the pool, sparse in the middle
    f = noise(n, n / 1050, 7) + .3 * noise(n, n / 400, 8); cut = np.interp(w, [0, .4, .6, .8, .88, .95], [1.0, .95, .5, .6, 1.5, 3]); m = smooth(-.35, 1.1, f - cut) * np.interp(w, [0, .4, .6], [.42, .44, .55]); m = gaussian_filter(m, .9, mode='wrap')
    ink = np.dstack([np.full((n, n), v) for v in (96., 134., 148.)]); C = C * (1 - m[..., None]) + ink * m[..., None]
    p = smooth(.2, 1.2, -f - .3) * smooth(.45, .6, w) * (1 - smooth(.85, .9, w)) * .3; C = C * (1 - p[..., None]) + np.array([216, 220, 216]) * p[..., None]
    # rose mottling, and the dark broken line where it meets the bare lip
    z = smooth(.86, .9, r) * (1 - smooth(.94, .955, r)); C += (z * np.clip(1.1 * noise(n, n / 420, 9) + .7 * noise(n, n / 110, 14) + .25 * rays(t, 10, 20, 30, 120), -2, 2))[..., None] * np.array([-4, -10, -8])
    e = np.exp(-((r - .957 - .004 * rays(t, 11, 9, 4, 40)) / .0045) ** 2) * smooth(-.4, .8, noise(n, n / 90, 12)); C = C * (1 - .13 * e[..., None])
    b = smooth(.95, .965, r); C += (b * noise(n, n / 300, 13))[..., None] * np.array([6, 6, 5]); return C
def glaze_out(n, q):
    d, t = polar(n); s = (1 - d) * np.hypot(*np.diff(OUTR, axis=0).T).sum() / .64       # mm down from the lip (disc is wound outwards-in)
    s = s + .35 * rays(t, 21, 9, 2, 26) * smooth(0, 2, s) + .2 * noise(n, n / 90, 22)
    C = ramp(s, [(0, (192, 104, 88)), (1.6, (192, 104, 90)), (2.6, (212, 156, 148)), (4.2, (232, 213, 206)), (9, (234, 227, 219)), (60, (231, 224, 215))]); f = noise(n, n / 700, 23); m = smooth(1.7, 2.6, f) * smooth(4, 9, s) * .35
    return C * (1 - m[..., None]) + np.array([150, 160, 160]) * m[..., None]
def material(name, tex, rough, rgb=None):
    m = bpy.data.materials.new(name); m.use_nodes = True; nt = m.node_tree; p = nt.nodes['Principled BSDF']; p.inputs['Roughness'].default_value = rough
    if tex is not None: f = TEX + name + '.jpg'; Image.fromarray(np.clip(tex, 0, 255).astype('u1')).save(f, quality=92); i = nt.nodes.new('ShaderNodeTexImage'); i.image = bpy.data.images.load(f); nt.links.new(i.outputs[0], p.inputs['Base Color'])
    else: p.inputs['Base Color'].default_value = (*[(c / 255) ** 2.2 for c in rgb], 1)
    return m
arc = lambda P: (lambda s: s / s[-1])(np.r_[0, np.cumsum(np.hypot(*np.diff(P, axis=0).T))])
# the outside's disc: lip at the edge, foot ring at .36
inside, _ = lathe('inside', IN, material('inside', glaze_in(2048, arc(IN)), .07)); outside, _ = lathe('outside', OUTR, material('outside', None, .16, (231, 224, 215)))
u = outside.data.uv_layers[0].data; a = np.empty(len(u) * 2, 'f4'); u.foreach_get('uv', a); a = a.reshape(-1, 2) - .5; k = np.hypot(*a.T) / .49; a *= ((1 - .64 * k) / np.maximum(k, 1e-6))[:, None]
# where the profile starts k is 0 and the direction is lost, so rebuild it from the vertices
li = np.empty(len(u), 'i4'); outside.data.loops.foreach_get('vertex_index', li); vi = li; ang = (vi % A) * 2 * math.pi / A; a = np.c_[np.cos(ang), np.sin(ang)] * (.49 * (1 - .64 * k))[:, None]; u.foreach_set('uv', (a + .5).astype('f4').ravel())
outside.data.materials[0] = material('glaze_out', glaze_out(1024, None), .16)
foot, _ = lathe('foot', FOOT, material('bisque', None, .85, (214, 196, 174))); under, _ = lathe('under', UNDER, material('under', None, .2, (231, 224, 215)))
bpy.ops.object.select_all(action='DESELECT')
for o in (inside, outside, foot, under): o.select_set(True)
bpy.context.view_layer.objects.active = inside; inside.name = 'dish'; bpy.ops.object.join(); d = inside
bpy.ops.object.mode_set(mode='EDIT'); bpy.ops.mesh.select_all(action='SELECT'); bpy.ops.mesh.remove_doubles(threshold=.002); bpy.ops.mesh.normals_make_consistent(inside=False); bpy.ops.object.mode_set(mode='OBJECT')
import bmesh
b = bmesh.new(); b.from_mesh(d.data); bad = sum(not e.is_manifold for e in b.edges); vol = b.calc_volume(); b.free(); assert bad == 0 and vol > 0, (bad, vol); d.data.transform(Matrix.Scale(.001, 4))
# shade it throws on the table
sc.render.engine = 'CYCLES'; sc.cycles.samples = 128; sc.cycles.use_denoising = False; w = bpy.data.worlds.new('w'); sc.world = w; w.light_settings.distance = .06
bpy.ops.mesh.primitive_plane_add(size=.2); fl = bpy.context.object; m = bpy.data.materials.new('f'); m.use_nodes = True; fl.data.materials.append(m); im = bpy.data.images.new('g', 512, 512, is_data=True); t = m.node_tree.nodes.new('ShaderNodeTexImage'); t.image = im; m.node_tree.nodes.active = t; bpy.ops.object.bake(type='AO', margin=8)
g = np.empty(512 * 512 * 4, 'f4'); im.pixels.foreach_get(g); g = gaussian_filter(g.reshape(512, 512, 4)[::-1, :, 0], 3, mode='nearest'); Image.fromarray((np.clip(g, 0, 1) * 255).astype('u1')).save(TEX + 'ground.jpg', quality=90); bpy.data.objects.remove(fl)
bpy.ops.object.select_all(action='SELECT'); bpy.ops.export_scene.gltf(filepath=OUT, export_format='GLB', export_image_format='JPEG', export_image_quality=92)
print('dish cm', [round(v * 100, 2) for v in d.dimensions], 'tris', sum(len(p.vertices) - 2 for p in d.data.polygons), os.path.getsize(OUT) // 1024, 'KB')
