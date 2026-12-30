"""Blender: reduce the sculpted shell, lay out its texture, paint every texel from its place on the shell, bake relief and shade, write the GLB."""
import os, sys, math, time
import numpy as np, bpy
from multiprocessing import get_context
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import shape as S, paint as PT
OUT, TEXD = os.environ['OUT'], os.environ['TEXD']; TEX = int(os.environ.get('TEX', 3072)); TRIS = 90000

def work(P): return PT.paint(P)
if __name__ == '__main__':
    t0 = time.time(); D = np.load(OUT + '/shell.npz'); V, F = D['V'].astype(float), D['F']; a, b, c = V[F[:, 0]], V[F[:, 1]], V[F[:, 2]]
    if np.einsum('ij,ij->', a, np.cross(b, c)) < 0: F = F[:, ::-1]
    bpy.ops.wm.read_factory_settings(use_empty=True); sc = bpy.context.scene
    me = bpy.data.meshes.new('shell'); me.from_pydata(V.tolist(), [], F.tolist()); o = bpy.data.objects.new('coconut_hide', me); sc.collection.objects.link(o); bpy.context.view_layer.objects.active = o; o.select_set(True)
    md = o.modifiers.new('d', 'DECIMATE'); md.ratio = TRIS / len(F); bpy.ops.object.modifier_apply(modifier='d'); bpy.ops.object.shade_smooth(); me = o.data; nf = len(me.polygons)
    # outside, inside and sawn edges are unwrapped apart
    fc = np.empty(nf * 3, 'f4'); me.polygons.foreach_get('center', fc); fc = fc.reshape(-1, 3).astype(float); do, di = np.abs(S.outer(fc)), np.abs(S.inner(fc)); part = np.where(np.minimum(do, di) > .07, 2, np.where(di < do, 1, 0))
    me.uv_layers.new(name='uv'); sc.tool_settings.mesh_select_mode = (False, False, True)
    for k in range(3):
        me.polygons.foreach_set('select', part == k); bpy.ops.object.mode_set(mode='EDIT'); bpy.ops.uv.smart_project(angle_limit=math.radians(60), island_margin=.004); bpy.ops.object.mode_set(mode='OBJECT')
    bpy.ops.object.mode_set(mode='EDIT'); bpy.ops.mesh.select_all(action='SELECT'); bpy.ops.uv.select_all(action='SELECT'); bpy.ops.uv.average_islands_scale(); bpy.ops.uv.pack_islands(margin=.003); bpy.ops.object.mode_set(mode='OBJECT')
    # where on the shell each texel lies
    sc.render.engine = 'CYCLES'; sc.cycles.samples = 1; sc.cycles.use_denoising = False; bk = sc.render.bake; bk.margin = 6; bk.use_clear = True
    mt = bpy.data.materials.new('coconut'); mt.use_nodes = True; nt = mt.node_tree; ln = nt.nodes; ll = nt.links; me.materials.append(mt); pb = ln['Principled BSDF']; pb.inputs['Roughness'].default_value = .92; pb.inputs['Specular IOR Level'].default_value = .2
    def image(name, n, fl=False):
        im = bpy.data.images.new(name, n, n, float_buffer=fl, is_data=name != 'colour'); t = ln.new('ShaderNodeTexImage'); t.image = im; t.name = name; return im, t
    pos, tp = image('pos', TEX, True); em = ln.new('ShaderNodeEmission'); ge = ln.new('ShaderNodeNewGeometry'); vm = ln.new('ShaderNodeVectorMath'); vm.operation = 'MULTIPLY_ADD'; vm.inputs[1].default_value = (.05,) * 3; vm.inputs[2].default_value = (.5,) * 3
    ll.new(ge.outputs['Position'], vm.inputs[0]); ll.new(vm.outputs[0], em.inputs[0]); mo = ln['Material Output']; ll.new(em.outputs[0], mo.inputs[0]); ln.active = tp; bpy.ops.object.bake(type='EMIT')
    A = np.empty(TEX * TEX * 4, 'f4'); pos.pixels.foreach_get(A); A = A.reshape(-1, 4); hit = A[:, :3].sum(1) > 0; P = (A[hit, :3].astype(float) - .5) / .05; print('texels', len(P), round(time.time() - t0), 's')
    with get_context('fork').Pool(4) as pool: R = pool.map(work, np.array_split(P, 24))
    col = np.concatenate([r[0] for r in R]); H = np.concatenate([r[1] for r in R]); print('painted', round(time.time() - t0), 's')
    ic, tc = image('colour', TEX); X = np.zeros((TEX * TEX, 4), 'f4'); X[:, 3] = 1; X[:, :3] = col.mean(0) ** (1 / 2.2); X[hit, :3] = col ** (1 / 2.2); ic.pixels.foreach_set(X.ravel()); ic.update()
    ih, th = image('height', TEX, True); X[:, :3] = 0; X[hit, :3] = H[:, None]; ih.pixels.foreach_set(X.ravel()); ih.update()
    # relief -> normal map
    ll.new(pb.outputs[0], mo.inputs[0]); bu = ln.new('ShaderNodeBump'); bu.inputs['Strength'].default_value = 1; bu.inputs['Distance'].default_value = 1.7; ll.new(th.outputs[0], bu.inputs['Height']); ll.new(bu.outputs[0], pb.inputs['Normal'])
    inr, tn = image('normal', TEX); ln.active = tn; sc.cycles.samples = 4; bpy.ops.object.bake(type='NORMAL')
    # shade of the shell on itself, then on the floor it stands on
    w = bpy.data.worlds.new('w'); sc.world = w; w.light_settings.distance = 14
    ia, ta = image('ao', 1024); ln.active = ta; sc.cycles.samples = 96; bpy.ops.object.bake(type='AO')
    bpy.ops.mesh.primitive_plane_add(size=28, location=(0, 0, 0)); fl = bpy.context.object; fm = bpy.data.materials.new('floor'); fm.use_nodes = True; fl.data.materials.append(fm); 
    ig = bpy.data.images.new('ground', 512, 512, is_data=True); t = fm.node_tree.nodes.new('ShaderNodeTexImage'); t.image = ig; fm.node_tree.nodes.active = t; sc.cycles.samples = 256; bpy.ops.object.bake(type='AO')
    from scipy.ndimage import gaussian_filter; q = np.empty(512 * 512 * 4, 'f4'); ig.pixels.foreach_get(q); q = q.reshape(512, 512, 4); q[..., :3] = gaussian_filter(q[..., 0], 2.5, mode='nearest')[..., None]; ig.pixels.foreach_set(q.ravel())
    ig.filepath_raw = TEXD + '/ground.jpg'; ig.file_format = 'JPEG'; ig.save(quality=90)
    bpy.data.objects.remove(fl); bpy.ops.object.select_all(action='DESELECT'); o.select_set(True); bpy.context.view_layer.objects.active = o; print('baked', round(time.time() - t0), 's')
    ll.new(tc.outputs[0], pb.inputs['Base Color']); nm = ln.new('ShaderNodeNormalMap'); ll.new(tn.outputs[0], nm.inputs['Color']); ll.new(nm.outputs[0], pb.inputs['Normal'])
    g = bpy.data.node_groups.new('glTF Material Output', 'ShaderNodeTree'); g.interface.new_socket('Occlusion', in_out='INPUT', socket_type='NodeSocketFloat'); gn = ln.new('ShaderNodeGroup'); gn.node_tree = g; ll.new(ta.outputs[0], gn.inputs[0])
    for n in (tp, th, em, ge, vm, bu): ln.remove(n)
    o.scale = (.01,) * 3; bpy.ops.object.transform_apply(scale=True)
    bpy.ops.export_scene.gltf(filepath=os.environ['GLB'], export_format='GLB', use_selection=True, export_image_format='JPEG', export_image_quality=88, export_tangents=False)
    print('tris', nf, os.path.getsize(os.environ['GLB']) // 1024, 'KB', round(time.time() - t0), 's')
