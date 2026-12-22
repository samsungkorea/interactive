"""high-resolution sculpt -> web GLB: decimated mesh, its fine relief and paint baked to textures"""
import bpy, os, math
import numpy as np
OUT = os.environ.get('OUT', '/tmp/gecko'); GLB = os.environ['GLB']; D = np.load(OUT + '/sculpt.npz')
TRIS, TEX = 120000, 3072
bpy.ops.wm.read_factory_settings(use_empty=True); sc = bpy.context.scene
sc.render.engine = 'CYCLES'; sc.cycles.samples = 4; sc.cycles.use_denoising = False


def sel(*o):
    bpy.ops.object.select_all(action='DESELECT')
    for x in o: x.select_set(True)
    bpy.context.view_layer.objects.active = o[-1]


def mesh(V, F):
    me = bpy.data.meshes.new('gecko')
    me.vertices.add(len(V)); me.vertices.foreach_set('co', V.ravel()); me.loops.add(F.size); me.loops.foreach_set('vertex_index', F.ravel().astype('i4'))
    me.polygons.add(len(F)); me.polygons.foreach_set('loop_start', np.arange(0, F.size, 3, 'i4')); me.update(calc_edges=True); me.shade_smooth(); return me


V, F = D['HV'], D['HF']; me = mesh(V, F)
hi = bpy.data.objects.new('hi', me); sc.collection.objects.link(hi)
lo = bpy.data.objects.new('leopard_gecko', mesh(D['V'], D['F'])); sc.collection.objects.link(lo)
a = me.color_attributes.new('col', 'FLOAT_COLOR', 'POINT'); a.data.foreach_set('color', np.c_[D['C'], np.ones(len(V))].astype('f4').ravel())
m = bpy.data.materials.new('hi'); m.use_nodes = True; n, l = m.node_tree.nodes, m.node_tree.links
b = n['Principled BSDF']; vc = n.new('ShaderNodeVertexColor'); vc.layer_name = 'col'
geo = n.new('ShaderNodeNewGeometry'); vo = n.new('ShaderNodeTexVoronoi'); vo.inputs['Scale'].default_value = 13      # the small scales between the knobs
bump = n.new('ShaderNodeBump'); bump.inputs['Strength'].default_value = .35; bump.inputs['Distance'].default_value = .02; bump.invert = True
l.new(geo.outputs['Position'], vo.inputs['Vector'])
sx = n.new('ShaderNodeSeparateXYZ'); mr = n.new('ShaderNodeMapRange'); l.new(geo.outputs['Position'], sx.inputs[0]); l.new(sx.outputs[0], mr.inputs['Value'])      # the head has scales of its own
for k, v_ in (('From Min', -4.6), ('From Max', -4.0), ('To Min', .5), ('To Max', 0)): mr.inputs[k].default_value = v_
l.new(mr.outputs[0], bump.inputs['Strength'])
l.new(vo.outputs['Distance'], bump.inputs['Height']); l.new(bump.outputs[0], b.inputs['Normal'])
em = n.new('ShaderNodeEmission'); l.new(vc.outputs[0], em.inputs[0]); me.materials.append(m)
sel(lo); d = lo.modifiers.new('d', 'DECIMATE'); d.ratio = TRIS / len(D['F']); bpy.ops.object.modifier_apply(modifier='d')
bpy.ops.object.mode_set(mode='EDIT'); bpy.ops.mesh.select_all(action='SELECT'); bpy.ops.uv.smart_project(angle_limit=math.radians(75), island_margin=.005); bpy.ops.object.mode_set(mode='OBJECT')
lm = bpy.data.materials.new('skin'); lm.use_nodes = True; lm.use_backface_culling = True; lo.data.materials.clear(); lo.data.materials.append(lm); ln, ll = lm.node_tree.nodes, lm.node_tree.links
ims = {}
for k in ('col', 'nrm'):
    im = bpy.data.images.new(k, TEX, TEX, alpha=False); im.colorspace_settings.name = 'sRGB' if k == 'col' else 'Non-Color'
    t = ln.new('ShaderNodeTexImage'); t.image = im; ims[k] = t
sel(hi, lo); bk = sc.render.bake; bk.use_selected_to_active = True; bk.cage_extrusion = .04; bk.max_ray_distance = .09; bk.margin = 24
ln.active = ims['nrm']; bpy.ops.object.bake(type='NORMAL')
l.new(em.outputs[0], n['Material Output'].inputs['Surface']); sc.cycles.samples = 2
ln.active = ims['col']; bpy.ops.object.bake(type='EMIT')
pb = ln['Principled BSDF']; pb.inputs['Roughness'].default_value = .55; pb.inputs['Specular IOR Level'].default_value = .3
nm = ln.new('ShaderNodeNormalMap'); ll.new(ims['col'].outputs[0], pb.inputs['Base Color']); ll.new(ims['nrm'].outputs[0], nm.inputs['Color']); ll.new(nm.outputs[0], pb.inputs['Normal'])
# eyes: dark iris netted with fine silver threads, scalloped slit pupil; the texture is laid flat across the eye
from scipy.ndimage import gaussian_filter, map_coordinates
N = 1024; yy, xx = np.mgrid[0:N, 0:N] / (N - 1) * 2 - 1; r = np.hypot(xx, yy); rng = np.random.default_rng(3)
hw = (.070 + .020 * np.abs(np.cos(yy * 13)) ** .7) * np.sqrt(np.clip(1 - (yy / .72) ** 2, 0, 1))                # slit with scalloped edges
dp = np.abs(xx) - hw                                                                                         # distance from the pupil
def noise(sy, sx):
    n = gaussian_filter(rng.standard_normal((N, N)), (sy, sx), mode='wrap'); return n / n.std()
def ridge(sy, sx, wob, w):                                     # thin branching threads, running out sideways from the slit
    n = noise(sy, sx); W = [np.arange(N)[:, None] + wob * noise(26, 26) + 90 * yy * np.abs(xx), np.arange(N)[None] + wob * noise(26, 26)]
    return np.clip(1 - np.abs(map_coordinates(n, np.broadcast_arrays(*W), order=1, mode='wrap')) / w, 0, 1)
sil = .95 * ridge(9, 15, 12, .34) + .45 * ridge(5, 8, 7, .30)
sil = sil * np.clip(.85 + .18 * noise(34, 34), .4, 1.3) * np.clip((.93 - r) / .45, 0, 1) ** .8
sil = np.maximum(sil, .55 * np.exp(-((dp - .018) / .010) ** 2) * (np.abs(yy) < .72) * np.clip(.55 + .45 * noise(14, 14), .1, 1))      # bright rim of the pupil
c = np.array([.020, .018, .017]) + np.array([.44, .415, .35]) * np.clip(sil, 0, 1)[..., None] ** 1.25
c = c * np.clip((.90 - r) / .12, .05, 1)[..., None]
p = np.clip(-dp / .010 + .5, 0, 1)[..., None]; c = c * (1 - p) + .0025 * p
ei = bpy.data.images.new('eye', N, N); ei.pixels.foreach_set(np.dstack([np.clip(c, 0, 1) ** (1 / 2.2), np.ones((N, N))]).astype('f4').ravel())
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
# the eyelids: a leopard gecko, unlike most geckos, has real ones. Two folds of skin each, tucked under the rim
# when open; shape keys "half" and "closed" slide them over the eyeball (two steps, so they follow its curve)
ld = bpy.data.materials.new('lid'); ld.use_nodes = True; q = ld.node_tree.nodes['Principled BSDF']
q.inputs['Base Color'].default_value = (.80, .72, .43, 1); q.inputs['Roughness'].default_value = .55
NA, NB = 41, 22
def lid(i, upper, t):
    """t 0 open .. 1 closed; the lids meet a little below the middle"""
    al = np.linspace(.10, math.pi - .10, NA)[:, None]; v = np.linspace(0, 1, NB)[None]
    edge = np.radians(62 + (-14 - 62) * t) if upper else np.radians(-58 + (-14 + 58) * t)
    back = np.radians(88 if upper else -84)
    be = back + (edge - back) * v
    r = re_ + .014 + (.012 if upper else .006) + .016 * np.exp(-((1 - v) / .10) ** 2) * np.sin(al) + .004 * np.sin(v * 34) * t * np.sin(al) * (v < .85)
    r = r - .03 * np.clip((v - .97) / .03, 0, 1) * np.sin(al)               # the edge turns in onto the eye
    fw, up, ot = D['eye_f'][i], D['eye_u'][i], D['eye_out'][i]; fw, up = fw * .94 - up * .34, up * .94 + fw * .34      # corner to corner
    P = r[..., None] * (np.cos(al)[..., None] * fw + np.sin(al)[..., None] * (np.cos(be)[..., None] * ot + np.sin(be)[..., None] * up))
    return (P + D['eye_c'][i]).reshape(-1, 3)
for i in range(2):
    P0, P1, P2 = (np.vstack([lid(i, True, t), lid(i, False, t)]) for t in (0, .5, 1)); fc = []
    for k in (0, NA * NB):
        for x in range(NA - 1):
            for y in range(NB - 1):
                j = k + x * NB + y; f4 = [j, j + 1, j + NB + 1, j + NB]
                nn = np.cross(P1[f4[1]] - P1[j], P1[f4[2]] - P1[j]); fc.append(f4 if nn @ (P1[j] - D['eye_c'][i]) > 0 else f4[::-1])
    lm_ = bpy.data.meshes.new(f'eyelids_{i}'); lm_.from_pydata(P0.tolist(), [], fc); lm_.shade_smooth(); lm_.materials.append(ld)
    o = bpy.data.objects.new(f'eyelids_{i}', lm_); sc.collection.objects.link(o)
    o.shape_key_add(name='open'); 
    for nm_, PP in (('half', P1), ('closed', P2)):
        o.shape_key_add(name=nm_).data.foreach_set('co', PP.astype('f4').ravel())
    objs.append(o)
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
sel(*objs)
bpy.ops.export_scene.gltf(filepath=GLB, export_format='GLB', use_selection=True, export_image_format='JPEG', export_jpeg_quality=88, export_animations=True, export_morph=True, export_morph_normal=True, export_frame_range=False)
print('tris', len(lo.data.polygons), os.path.getsize(GLB) // 1024, 'KB')
