"""clay renders of the sculpt from the photos' angles:  python3 clay.py view,view,..."""
import bpy, os, sys, math
import numpy as np
from mathutils import Vector
OUT = os.environ.get('OUT', '/tmp/gecko'); D = np.load(OUT + '/sculpt.npz')
bpy.ops.wm.read_factory_settings(use_empty=True); sc = bpy.context.scene


def mat(n, c, r):
    m = bpy.data.materials.new(n); m.use_nodes = True; b = m.node_tree.nodes['Principled BSDF']
    b.inputs['Base Color'].default_value = (*c, 1); b.inputs['Roughness'].default_value = r; return m


me = bpy.data.meshes.new('g'); V, F = D['V'], D['F']
me.vertices.add(len(V)); me.vertices.foreach_set('co', V.ravel()); me.loops.add(F.size); me.loops.foreach_set('vertex_index', F.ravel().astype('i4'))
me.polygons.add(len(F)); me.polygons.foreach_set('loop_start', np.arange(0, F.size, 3, 'i4')); me.update(calc_edges=True); me.shade_smooth()
ob = bpy.data.objects.new('g', me); sc.collection.objects.link(ob); me.materials.append(mat('clay', (.55, .50, .44), .6))
if os.environ.get('COL'):
    a = me.color_attributes.new('col', 'FLOAT_COLOR', 'POINT'); a.data.foreach_set('color', np.c_[D['C'], np.ones(len(V))].astype('f4').ravel())
    nt = me.materials[0].node_tree; at = nt.nodes.new('ShaderNodeVertexColor'); at.layer_name = 'col'; nt.links.new(at.outputs[0], nt.nodes['Principled BSDF'].inputs['Base Color'])
em = mat('eye', (.02, .02, .02), .08)
for c in D['eye_c']:
    bpy.ops.mesh.primitive_uv_sphere_add(segments=48, ring_count=24, radius=float(D['eye_r']), location=c); o = bpy.context.object
    bpy.ops.object.shade_smooth(); o.data.materials.append(em)
bpy.ops.mesh.primitive_plane_add(size=300); bpy.context.object.data.materials.append(mat('floor', (.8, .8, .8), .9))
sc.render.engine = 'CYCLES'; sc.cycles.samples = 24; sc.cycles.use_denoising = False
w = bpy.data.worlds.new('w'); sc.world = w; w.use_nodes = True; w.node_tree.nodes['Background'].inputs[0].default_value = (.8, .85, .9, 1); w.node_tree.nodes['Background'].inputs[1].default_value = .55
s = bpy.data.objects.new('s', bpy.data.lights.new('s', 'SUN')); s.data.energy = 3.2; s.data.angle = .15; s.rotation_euler = (math.radians(-38), math.radians(28), 0); sc.collection.objects.link(s)
cam = bpy.data.objects.new('c', bpy.data.cameras.new('c')); sc.collection.objects.link(cam); sc.camera = cam
sc.view_settings.view_transform = 'Standard'
# name: azimuth from the animal's front towards its left, elevation, target, distance, lens, size
VW = {'o1': (-72, 50, (-2.5, .15, 2.5), 30, 165, (930, 803)), 'o2': (-66, 40, (-2.6, .15, 2.6), 30, 165, (930, 803)), 'o3': (-78, 60, (-2.6, .15, 2.6), 30, 165, (930, 803)), 'face': (7, 1, (-1.5, .27, 2.72), 26, 190, (1000, 720)), 'above': (180, 58, (-2.3, .2, 2.6), 30, 215, (800, 1000)), 'three': (48, 12, (-2.2, .25, 2.6), 40, 210, (1000, 760)), 'match': (70, 4, (-2.02, .25, 2.85), 40, 355, (1000, 630)), 'q80': (52, 17, (-9.5, .3, 1.3), 46, 72, (1000, 490)), 'side': (90, 6, (-10, 0, 1.6), 50, 70, (1000, 420)),
      'top': (90, 89.9, (-10.2, 0, 1), 50, 70, (1000, 480)), 'head': (62, 8, (-2.6, .2, 2.3), 18, 90, (1000, 666)),
      'headtop': (90, 89.9, (-2.4, .2, 2), 18, 80, (1000, 666)), 'front': (8, 14, (-3, .2, 1.8), 26, 75, (1000, 666)),
      'back': (140, 24, (-10.5, 0, 1.2), 46, 72, (1000, 560)), 'hand': (60, 30, (-5, 2.2, .7), 14, 80, (1000, 666)),
      'foot': (70, 30, (-10.4, 2.3, .8), 14, 80, (1000, 666)), 'right': (-55, 20, (-9.5, 0, 1.3), 46, 72, (1000, 560))}
for n in sys.argv[1].split(','):
    az, el, t, d, le, sz = VW[n]; az, el = math.radians(az), math.radians(el)
    v = Vector((math.cos(az) * math.cos(el), math.sin(az) * math.cos(el), math.sin(el))); t = Vector(t)
    cam.location = t + v * d; cam.rotation_euler = (-v).to_track_quat('-Z', 'Y').to_euler(); cam.data.lens = le
    sc.render.resolution_x, sc.render.resolution_y = sz; sc.render.filepath = f'{OUT}/{os.environ.get("PRE", "")}{n}.png'; bpy.ops.render.render(write_still=True)
