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


V, F = D['V'], D['F']; me = bpy.data.meshes.new('gecko')
me.vertices.add(len(V)); me.vertices.foreach_set('co', V.ravel()); me.loops.add(F.size); me.loops.foreach_set('vertex_index', F.ravel().astype('i4'))
me.polygons.add(len(F)); me.polygons.foreach_set('loop_start', np.arange(0, F.size, 3, 'i4')); me.update(calc_edges=True); me.shade_smooth()
hi = bpy.data.objects.new('hi', me); sc.collection.objects.link(hi)
lo = bpy.data.objects.new('leopard_gecko', me.copy()); sc.collection.objects.link(lo)
a = me.color_attributes.new('col', 'FLOAT_COLOR', 'POINT'); a.data.foreach_set('color', np.c_[D['C'], np.ones(len(V))].astype('f4').ravel())
m = bpy.data.materials.new('hi'); m.use_nodes = True; n, l = m.node_tree.nodes, m.node_tree.links
b = n['Principled BSDF']; vc = n.new('ShaderNodeVertexColor'); vc.layer_name = 'col'
geo = n.new('ShaderNodeNewGeometry'); vo = n.new('ShaderNodeTexVoronoi'); vo.inputs['Scale'].default_value = 13      # the small scales between the knobs
bump = n.new('ShaderNodeBump'); bump.inputs['Strength'].default_value = .35; bump.inputs['Distance'].default_value = .02; bump.invert = True
l.new(geo.outputs['Position'], vo.inputs['Vector']); l.new(vo.outputs['Distance'], bump.inputs['Height']); l.new(bump.outputs[0], b.inputs['Normal'])
em = n.new('ShaderNodeEmission'); l.new(vc.outputs[0], em.inputs[0]); me.materials.append(m)
sel(lo); d = lo.modifiers.new('d', 'DECIMATE'); d.ratio = TRIS / len(F); bpy.ops.object.modifier_apply(modifier='d')
bpy.ops.object.mode_set(mode='EDIT'); bpy.ops.mesh.select_all(action='SELECT'); bpy.ops.uv.smart_project(angle_limit=math.radians(75), island_margin=.002); bpy.ops.object.mode_set(mode='OBJECT')
lm = bpy.data.materials.new('skin'); lm.use_nodes = True; lo.data.materials.clear(); lo.data.materials.append(lm); ln, ll = lm.node_tree.nodes, lm.node_tree.links
ims = {}
for k in ('col', 'nrm'):
    im = bpy.data.images.new(k, TEX, TEX, alpha=False); im.colorspace_settings.name = 'sRGB' if k == 'col' else 'Non-Color'
    t = ln.new('ShaderNodeTexImage'); t.image = im; ims[k] = t
sel(hi, lo); bk = sc.render.bake; bk.use_selected_to_active = True; bk.cage_extrusion = .04; bk.max_ray_distance = .09; bk.margin = 8
ln.active = ims['nrm']; bpy.ops.object.bake(type='NORMAL')
l.new(em.outputs[0], n['Material Output'].inputs['Surface']); sc.cycles.samples = 2
ln.active = ims['col']; bpy.ops.object.bake(type='EMIT')
pb = ln['Principled BSDF']; pb.inputs['Roughness'].default_value = .55; pb.inputs['Specular IOR Level'].default_value = .3
nm = ln.new('ShaderNodeNormalMap'); ll.new(ims['col'].outputs[0], pb.inputs['Base Color']); ll.new(ims['nrm'].outputs[0], nm.inputs['Color']); ll.new(nm.outputs[0], pb.inputs['Normal'])
# eyes: silver iris netted with dark veins, wavy slit pupil; the texture is laid flat across the eye
N = 512; yy, xx = np.mgrid[0:N, 0:N] / (N - 1) * 2 - 1; r = np.hypot(xx, yy); rng = np.random.default_rng(1)
g = np.zeros((N, N)); th = np.arctan2(yy, xx)
for i in range(40):
    a0, k, w = rng.uniform(0, 6.28), rng.uniform(0, 3.14), rng.uniform(16, 42); g += np.sin(w * (np.cos(k) * xx + np.sin(k) * yy) + a0) / 6
vein = np.clip(1 - np.abs(g) / .45, 0, 1)[..., None]
c = np.array([.40, .385, .33]) * (1 - .45 * np.clip(r / .85, 0, 1))[..., None]; c = c * (1 - .6 * vein)
c *= np.clip((.90 - r) / .10, .06, 1)[..., None]
hw = (.085 + .025 * np.cos(yy * 22)) * np.sqrt(np.clip(1 - (yy / .74) ** 2, 0, 1)); p = np.clip((hw + .012 - np.abs(xx)) / .015, 0, 1)[..., None]
c = c * (1 - p) + .004 * p
ei = bpy.data.images.new('eye', N, N); ei.pixels.foreach_set(np.dstack([np.clip(c, 0, 1) ** (1 / 2.2), np.ones((N, N))]).astype('f4').ravel())
e = bpy.data.materials.new('eye'); e.use_nodes = True; t = e.node_tree.nodes.new('ShaderNodeTexImage'); t.image = ei
q = e.node_tree.nodes['Principled BSDF']; e.node_tree.links.new(t.outputs[0], q.inputs['Base Color']); q.inputs['Roughness'].default_value = .07
objs = [lo]
for i in range(2):
    bpy.ops.mesh.primitive_uv_sphere_add(segments=48, ring_count=24, radius=float(D['eye_r']), location=D['eye_c'][i]); o = bpy.context.object; o.name = f'eye_{i}'
    bpy.ops.object.shade_smooth(); o.data.materials.append(e)
    uv = o.data.uv_layers.active.data
    for lp in o.data.loops:
        w = np.array(o.data.vertices[lp.vertex_index].co) / float(D['eye_r']); uv[lp.index].uv = (w @ D['eye_f'][i] * .5 / .95 + .5, w @ D['eye_u'][i] * .5 / .95 + .5)
    objs.append(o)
for o in objs:
    for v in o.data.vertices: pass
    sel(o); bpy.ops.object.transform_apply(location=True, rotation=True, scale=True)
    o.data.transform(__import__('mathutils').Matrix.Diagonal((.01, .01, .01, 1)) @ __import__('mathutils').Matrix.Translation((10.2, 0, 0)))
sel(*objs)
bpy.ops.export_scene.gltf(filepath=GLB, export_format='GLB', use_selection=True, export_image_format='JPEG', export_jpeg_quality=88, export_animations=False)
print('tris', len(lo.data.polygons), os.path.getsize(GLB) // 1024, 'KB')
