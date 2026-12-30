"""high-resolution sculpt -> web GLB: decimated mesh, its fine relief and paint baked to textures"""
import bpy, os, math
import numpy as np
OUT = os.environ.get('OUT', '/tmp/gecko'); D = np.load(OUT + '/sculpt.npz')
TRIS, TEX = 120000, 3072
bpy.ops.wm.read_factory_settings(use_empty=True); sc = bpy.context.scene; sc.tool_settings.mesh_select_mode = (False, False, True)
sc.render.engine = 'CYCLES'; sc.cycles.samples = 4; sc.cycles.use_denoising = False


def sel(*o):
    bpy.ops.object.select_all(action='DESELECT')
    for x in o: x.select_set(True)
    bpy.context.view_layer.objects.active = o[-1]


def mesh(V, F):
    me = bpy.data.meshes.new('gecko')
    me.vertices.add(len(V)); me.vertices.foreach_set('co', V.ravel()); me.loops.add(F.size); me.loops.foreach_set('vertex_index', F.ravel().astype('i4'))
    me.polygons.add(len(F)); me.polygons.foreach_set('loop_start', np.arange(0, F.size, 3, 'i4')); me.update(calc_edges=True); me.shade_smooth(); return me


V, F = D['V'], D['F']; me = mesh(V, F)
hi = bpy.data.objects.new('hi', me); sc.collection.objects.link(hi)
lo = bpy.data.objects.new('leopard_gecko', mesh(D['V'], D['F'])); sc.collection.objects.link(lo)
a = me.color_attributes.new('col', 'FLOAT_COLOR', 'POINT'); a.data.foreach_set('color', np.c_[D['C'], np.ones(len(V))].astype('f4').ravel())
a = me.color_attributes.new('col2', 'FLOAT_COLOR', 'POINT'); a.data.foreach_set('color', np.c_[D['C2'], np.ones(len(V))].astype('f4').ravel())
m = bpy.data.materials.new('hi'); m.use_nodes = True; n, l = m.node_tree.nodes, m.node_tree.links
b = n['Principled BSDF']; vc = n.new('ShaderNodeVertexColor'); vc.layer_name = 'col'
geo = n.new('ShaderNodeNewGeometry'); vo = n.new('ShaderNodeTexVoronoi'); vo.inputs['Scale'].default_value = 13      # the small scales between the knobs
bump = n.new('ShaderNodeBump'); bump.inputs['Strength'].default_value = .35; bump.inputs['Distance'].default_value = .02; bump.invert = True
l.new(geo.outputs['Position'], vo.inputs['Vector'])
l.new(vo.outputs['Distance'], bump.inputs['Height']); l.new(bump.outputs[0], b.inputs['Normal'])
em = n.new('ShaderNodeEmission'); l.new(vc.outputs[0], em.inputs[0]); me.materials.append(m)
sel(lo); d = lo.modifiers.new('d', 'DECIMATE'); d.ratio = TRIS / len(D['F']); bpy.ops.object.modifier_apply(modifier='d')
# texture layout. A flat projection may lay a limb over the flank behind it, or an ear pit under the skin beside it, and the two
# would then share texels: trunk, limbs and pits are unwrapped apart, and whatever still overlaps is cut up again
import sculpt as S
nf = len(lo.data.polygons); fc = np.empty(nf * 3, 'f4'); lo.data.polygons.foreach_get('center', fc); fc = fc.reshape(-1, 3).astype(float)
dt = S.trunk(fc); part = np.zeros(nf, int)
near = np.stack([np.min([S.cone(fc, m['J'][k], m['J'][k + 1], 0, 0) for k in range(3)], 0) for m in S.LIMBS], 1); part[dt > .12] = near.argmin(1)[dt > .12] + 1
for k, sg in enumerate((1, -1)): part[(np.linalg.norm((fc - S.place(2.82, 0, sg * 1.47, .20)) / [.19, .27, .34], axis=1) < 1) & (dt < -.02)] = 5 + k
def unwrap(sel_, ang):
    lo.data.polygons.foreach_set('select', sel_); bpy.ops.object.mode_set(mode='EDIT'); bpy.ops.uv.smart_project(angle_limit=math.radians(ang), island_margin=.005); bpy.ops.object.mode_set(mode='OBJECT')
def pack():
    bpy.ops.object.mode_set(mode='EDIT'); bpy.ops.mesh.select_all(action='SELECT'); bpy.ops.uv.select_all(action='SELECT'); bpy.ops.uv.average_islands_scale(); bpy.ops.uv.pack_islands(margin=.003); bpy.ops.object.mode_set(mode='OBJECT')
def overlaps(R=4096):
    """faces drawn over texels that belong to another face: found by rasterising all of them, ids against ids"""
    uv = np.empty(nf * 6, 'f4'); lo.data.uv_layers.active.data.foreach_get('uv', uv); T = uv.reshape(-1, 3, 2).astype(float) * R; own = np.full(R * R, -1); bad = np.zeros(nf, bool)
    lo_ = np.floor(T.min(1)).astype(int); sz = np.ceil(T.max(1)).astype(int) - lo_ + 1; e1, e2 = T[:, 1] - T[:, 0], T[:, 2] - T[:, 0]; det = e1[:, 0] * e2[:, 1] - e1[:, 1] * e2[:, 0]; det[det == 0] = 1e-12; hits = []
    for x in range(sz[:, 0].max()):
        for y in range(sz[:, 1].max()):
            f = np.nonzero((x < sz[:, 0]) & (y < sz[:, 1]))[0]; p = lo_[f] + [x, y] + .5 - T[f, 0]
            u = (p[:, 0] * e2[f, 1] - p[:, 1] * e2[f, 0]) / det[f]; v = (e1[f, 0] * p[:, 1] - e1[f, 1] * p[:, 0]) / det[f]; k = (u > .02) & (v > .02) & (u + v < .98); q = lo_[f[k]] + [x, y]; hits.append(np.c_[q[:, 1] * R + q[:, 0], f[k]])
    H = np.concatenate(hits); H = H[np.argsort(H[:, 0], kind='stable')]; d = np.nonzero(H[1:, 0] == H[:-1, 0])[0]; bad[H[d, 1]] = True; bad[H[d + 1, 1]] = True; return bad
bpy.ops.object.mode_set(mode='OBJECT')
for k in range(7): unwrap(part == k, 75 if k < 5 else 40)
pack(); bad = overlaps(); print('overlapping faces', bad.sum(), end=' ')
for ang in (45, 30, 20):
    if not bad.any(): break
    for k in (1, 0): unwrap(bad & ((dt > .12) == k), ang)
    pack(); bad = overlaps(); print('->', bad.sum(), end=' ')
print()
lm = bpy.data.materials.new('skin'); lm.use_nodes = True; lm.use_backface_culling = True; lo.data.materials.clear(); lo.data.materials.append(lm); ln, ll = lm.node_tree.nodes, lm.node_tree.links
ims = {}
for k in ('col', 'nrm'):
    im = bpy.data.images.new(k, TEX, TEX, alpha=False); im.colorspace_settings.name = 'sRGB' if k == 'col' else 'Non-Color'
    t = ln.new('ShaderNodeTexImage'); t.image = im; ims[k] = t
sel(hi, lo); bk = sc.render.bake; bk.use_selected_to_active = True; bk.cage_extrusion = .02; bk.max_ray_distance = .05; bk.margin = 24
ln.active = ims['nrm']; bpy.ops.object.bake(type='NORMAL')
l.new(em.outputs[0], n['Material Output'].inputs['Surface']); sc.cycles.samples = 2
ln.active = ims['col']; bpy.ops.object.bake(type='EMIT')
# the second morph shares mesh and UVs: only another colour texture, kept beside the GLB for the viewer to swap in
MORPH = os.environ.get('MORPH', OUT); im = bpy.data.images.new('tangerine', TEX, TEX, alpha=False); t = ln.new('ShaderNodeTexImage'); t.image = im; ln.active = t; vc.layer_name = 'col2'; bpy.ops.object.bake(type='EMIT')
im.filepath_raw = MORPH + '/tangerine.jpg'; im.file_format = 'JPEG'; im.save(quality=88); ln.remove(t); bpy.data.images.remove(im)
pb = ln['Principled BSDF']; pb.inputs['Roughness'].default_value = .55; pb.inputs['Specular IOR Level'].default_value = .3
nm = ln.new('ShaderNodeNormalMap'); ll.new(ims['col'].outputs[0], pb.inputs['Base Color']); ll.new(ims['nrm'].outputs[0], nm.inputs['Color']); ll.new(nm.outputs[0], pb.inputs['Normal'])
# eyes: dark iris netted with fine silver threads; the texture is laid flat across the eye
from scipy.ndimage import gaussian_filter, map_coordinates
N = 1024; yy, xx = np.mgrid[0:N, 0:N] / (N - 1) * 2 - 1; r = np.hypot(xx, yy); rng = np.random.default_rng(3)
def noise(sy, sx):
    n = gaussian_filter(rng.standard_normal((N, N)), (sy, sx), mode='wrap'); return n / n.std()
def ridge(sy, sx, wob, w):                                     # thin branching threads, running out sideways from the slit
    n = noise(sy, sx); W = [np.arange(N)[:, None] + wob * noise(26, 26) + 90 * yy * np.abs(xx), np.arange(N)[None] + wob * noise(26, 26)]
    return np.clip(1 - np.abs(map_coordinates(n, np.broadcast_arrays(*W), order=1, mode='wrap')) / w, 0, 1)
sil = .95 * ridge(9, 15, 12, .34) + .45 * ridge(5, 8, 7, .30)
sil = sil * np.clip(.85 + .18 * noise(34, 34), .4, 1.3) * np.clip((.93 - r) / .45, 0, 1) ** .8
rn = np.clip(.55 + .45 * noise(14, 14), .1, 1)
def eye(name, hw):                                             # the same iris round a pupil of half-width hw
    dp = np.abs(xx) - hw; s_ = np.maximum(sil, .55 * np.exp(-((dp - .018) / .010) ** 2) * (np.abs(yy) < .72) * rn)                      # bright rim of the pupil
    c = np.array([.020, .018, .017]) + np.array([.44, .415, .35]) * np.clip(s_, 0, 1)[..., None] ** 1.25
    c = c * np.clip((.90 - r) / .12, .05, 1)[..., None]
    p = np.clip(-dp / .010 + .5, 0, 1)[..., None]; c = c * (1 - p) + .0025 * p
    im = bpy.data.images.new(name, N, N); im.pixels.foreach_set(np.dstack([np.clip(c, 0, 1) ** (1 / 2.2), np.ones((N, N))]).astype('f4').ravel()); return im
ei = eye('eye', .37 * np.sqrt(np.clip(1 - (yy / .75) ** 2, 0, 1)) * (1 + .02 * np.cos(yy * 13)))                 # half open, for the night: in the model
im = eye('eye_day', (.070 + .020 * np.abs(np.cos(yy * 13)) ** .7) * np.sqrt(np.clip(1 - (yy / .72) ** 2, 0, 1)))   # scalloped slit, for the day: beside it
im.filepath_raw = MORPH + '/eye_day.jpg'; im.file_format = 'JPEG'; im.save(quality=90); bpy.data.images.remove(im)
e = bpy.data.materials.new('eye'); e.use_nodes = True; t = e.node_tree.nodes.new('ShaderNodeTexImage'); t.image = ei
q = e.node_tree.nodes['Principled BSDF']; e.node_tree.links.new(t.outputs[0], q.inputs['Base Color']); q.inputs['Roughness'].default_value = .07
objs = [lo]; re_ = float(D['eye_r'])
for i in range(2):
    bpy.ops.mesh.primitive_uv_sphere_add(segments=48, ring_count=24, radius=re_, location=D['eye_c'][i]); o = bpy.context.object; o.name = f'eye_{i}'
    bpy.ops.object.shade_smooth(); o.data.materials.append(e)
    uv = o.data.uv_layers.active.data
    for lp in o.data.loops:
        w = np.array(o.data.vertices[lp.vertex_index].co) / re_; uv[lp.index].uv = (w @ D['eye_f'][i] * .5 / .95 + .5, w @ D['eye_u'][i] * .5 / .95 + .5)
    objs.append(o)
# the eyelids: a leopard gecko, unlike most geckos, has real ones. Each is one fold of skin that grows out of the
# dome round the eye and ends in the lip one sees; the shape keys "half" and "closed" draw that same lip over the eyeball
from mathutils import Vector
from mathutils.bvhtree import BVHTree
bv = BVHTree.FromPolygons(D['V'].tolist(), D['F'].tolist())
CF, CR = D['corners']; NU, NO, NL, NI = 49, 44, 7, 10
li_ = bpy.data.images.new('lid', 4, 64); g = np.linspace(0, 1, 64)[:, None]; k = np.clip((g - .22) / .40, 0, 1); k = k * k * (3 - 2 * k)
li_.pixels.foreach_set(np.repeat(np.c_[np.array([.93, .825, .42]) * (1 - k) + np.array([.93, .885, .69]) * k, np.ones(64)][:, None], 4, 1).astype('f4').ravel())
ld = bpy.data.materials.new('lid'); ld.use_nodes = True; q = ld.node_tree.nodes['Principled BSDF']; q.inputs['Roughness'].default_value = .55
t = ld.node_tree.nodes.new('ShaderNodeTexImage'); t.image = li_; ld.node_tree.links.new(t.outputs[0], q.inputs['Base Color'])


def edge(upper, out):
    """the rim of the opening from the front corner to the hind one, `out` beyond it; plane coordinates"""
    a = np.linspace(CF, CR if upper else CR - 2 * np.pi, 400); r = np.interp((a + np.pi) % (2 * np.pi) - np.pi, D['open_a'], D['open_r'], period=2 * np.pi)
    p = np.c_[r * np.cos(a), r * np.sin(a)]; l = np.r_[0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]; u = np.linspace(0, l[-1], NU)
    p = np.c_[np.interp(u, l, p[:, 0]), np.interp(u, l, p[:, 1])]; return p * (1 + out / np.linalg.norm(p, axis=1))[:, None]


def lid(i, upper, t):
    B = np.array([D['eye_f'][i], D['eye_u'][i], D['eye_out'][i]]); c = D['eye_c'][i]; w = np.sin(np.pi * np.linspace(0, 1, NU))
    U, L = edge(True, 0), edge(False, 0); M = .20 * U + .80 * L                                # where they meet, low on the eye
    lip = (U if upper else L) * (1 - t) + M * t
    root = edge(upper, 0) ; root = root * (1 + ((.105 if upper else .075) * w ** .5 + .02) / np.linalg.norm(root, axis=1))[:, None]
    R = []
    for x, y in root:                                                                          # rooted just under the skin
        o = Vector(c + B.T @ [x, y, 1.0]); h = bv.ray_cast(o, Vector(-B[2]))[0]; R.append(B @ (np.array(h) - c))
    R = np.array(R); r0 = np.linalg.norm(R, axis=1) - .014; R /= np.linalg.norm(R, axis=1)[:, None]
    uu = np.linspace(0, 1, NU); stand = (.060 + .055 * np.exp(-((uu - .68) / .24) ** 2)) * w ** .4 if upper else .030 * w ** .4    # the open upper lid juts like a visor
    rl = re_ + .012 + stand * (1 - t) + (.022 if upper else .012) * t * w ** .4
    z = np.sqrt(np.maximum(rl ** 2 - (lip ** 2).sum(1), .02 ** 2)); T = np.c_[lip, z]; T /= np.linalg.norm(T, axis=1)[:, None]
    hl = (.020 if upper else .017) * (.25 + .75 * w ** .5)
    def sheet(v):
        d = R * (1 - v) + T * v; d /= np.linalg.norm(d, axis=1)[:, None]
        k = 1 - (1 - v) ** 2.2; r = r0 * (1 - k) + rl * k; r = np.maximum(r, re_ + .020 * np.minimum(1, w * 3) + .004) + .016 * np.sin(np.pi * v) * w ** .5
        if upper:                                              # as it is drawn down, the skin lies in fine creases along the lip
            f = 2 * np.pi * (5 * v ** 1.5 + .22 * np.sin(uu * 7) + .13 * np.sin(uu * 17 + 1)); r = r + .0022 * (1 + .5 * np.sin(uu * 11 + v * 9)) * t * w * np.clip(v / .15, 0, 1) * np.clip((.95 - v) / .12, 0, 1) * (np.abs(np.sin(f / 2)) - .64)
        return d, r
    P = []
    for v in np.linspace(0, 1, NO): d, r = sheet(v); P.append(d * (r + hl * (.5 + .5 * v))[:, None])
    d, r = sheet(1.0); d1, r1 = sheet(.93); tg = d * r[:, None] - d1 * r1[:, None]; tg -= d * (tg * d).sum(1)[:, None]; tg /= np.maximum(np.linalg.norm(tg, axis=1), 1e-6)[:, None]
    for a in np.linspace(0, np.pi, NL + 2)[1:-1]: P.append(d * (r + hl * np.cos(a))[:, None] + tg * (hl * np.sin(a))[:, None])      # the rounded lip
    for v in np.linspace(1, 0, NI): d, r = sheet(v); P.append(d * np.maximum(r - hl, re_ + .003)[:, None])
    return (np.array(P).transpose(1, 0, 2) @ B + c).reshape(-1, 3)


NP = NO + NL + NI; vv = np.r_[np.linspace(0, .86, NO), np.linspace(.88, 1, NL), np.linspace(1, .9, NI)]
for i in range(2):
    P0, P1, P2 = (np.vstack([lid(i, True, t), lid(i, False, t)]) for t in (0, .5, 1)); fc = []
    for k in (0, NU * NP):
        j = k + (NU // 2) * NP + NO // 2; nn = np.cross(P2[j + 1] - P2[j], P2[j + NP] - P2[j]); fl = nn @ (P2[j] - D['eye_c'][i]) > 0
        for x in range(NU - 1):
            for y in range(NP - 1):
                j = k + x * NP + y; f4 = [j, j + 1, j + NP + 1, j + NP]; fc.append(f4 if fl else f4[::-1])
    lm_ = bpy.data.meshes.new(f'eyelids_{i}'); lm_.from_pydata(P0.tolist(), [], fc); lm_.shade_smooth(); lm_.materials.append(ld)
    uv = lm_.uv_layers.new().data
    for lp in lm_.loops: uv[lp.index].uv = (.5, min(max(vv[lp.vertex_index % NP], .01), .99))
    o = bpy.data.objects.new(f'eyelids_{i}', lm_); sc.collection.objects.link(o)
    o.shape_key_add(name='open')
    for nm_, PP in (('half', P1), ('closed', P2)):
        o.shape_key_add(name=nm_).data.foreach_set('co', PP.astype('f4').ravel())
    objs.append(o)
# the head to scale: seen from above it is some 23 % of the body's length across, so all of it (eyes and lids too) shrinks
# towards the nape, easing out along the neck; the hands beside it are left alone
HEAD, NAPE = .93, np.array([-4.6, .01, 2.18])
def shrink(P):
    ss = lambda a, b, x: (lambda t: t * t * (3 - 2 * t))(np.clip((x - a) / (b - a), 0, 1))
    w = ss(-4.5, -3.2, P[:, 0]) * ss(.95, 1.35, P[:, 2]); return NAPE + (P - NAPE) * (1 - (1 - HEAD) * w)[:, None]
P = np.empty(len(lo.data.vertices) * 3, 'f4'); lo.data.vertices.foreach_get('co', P)
lo.data.attributes.new('rest', 'FLOAT_VECTOR', 'POINT').data.foreach_set('vector', P)          # the sculpt's own coordinates, for rig.py
for o in objs:
    if o is not lo and not o.data.shape_keys: sel(o); bpy.ops.object.transform_apply(location=True, rotation=True, scale=True)
    for co in ([k.data for k in o.data.shape_keys.key_blocks] if o.data.shape_keys else []) + [o.data.vertices]:
        P = np.empty(len(co) * 3, 'f4'); co.foreach_get('co', P); co.foreach_set('co', shrink(P.reshape(-1, 3).astype(float)).astype('f4').ravel())
    o.data.update()
from mathutils import Matrix
MT = Matrix.Diagonal((.01, .01, .01, 1)) @ Matrix.Translation((10.2, 0, 0))
for o in objs:
    if not o.data.shape_keys:
        sel(o); bpy.ops.object.transform_apply(location=True, rotation=True, scale=True)
    o.data.transform(MT, shape_keys=True)
# a blink, as an animation of the lids
sc.render.fps = 30
for o in objs[3:]:
    kb = o.data.shape_keys.key_blocks
    for fr, h, cl in ((1, 0, 0), (4, 1, 0), (7, 0, 1), (10, 0, 1), (14, 1, 0), (19, 0, 0)):
        kb['half'].value, kb['closed'].value = h, cl
        kb['half'].keyframe_insert('value', frame=fr); kb['closed'].keyframe_insert('value', frame=fr)
    o.data.shape_keys.animation_data.action.name = 'blink'
sc.frame_set(1)
for im in bpy.data.images:
    if im.source == 'GENERATED': im.pack()
for o in list(sc.collection.objects):
    if o not in objs: bpy.data.objects.remove(o)
bpy.ops.wm.save_as_mainfile(filepath=OUT + '/model.blend')
print('tris', len(lo.data.polygons))
