"""Leopard gecko modelled in Blender (run with the bpy module: python3 blender/gecko_blend.py).

The body, legs and toes are one connected surface grown with a skin modifier over the animal's
skeleton line (spine, limbs, digits), then subdivided and shaped: head, jaw, eye sockets, limb
muscles, palms. Proportions: side profile from reference/side_photo.jpg, widths from
reference/top_photo.jpg (both measured in rig_gecko.py), limb lengths after Fuller et al. 2011.
Model axes: cm, snout at X=0, body along -X, Z up, +Y the animal's right.
"""
import math, os, sys
import numpy as np
import bpy, bmesh
from mathutils import Vector, Matrix

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
import contextlib, io
with contextlib.redirect_stdout(io.StringIO()):
    import rig_gecko as RG

OUT = os.environ.get('OUT', '/tmp/gecko_blend')
os.makedirs(OUT, exist_ok=True)


def smooth(a, b, x):
    t = np.clip((np.asarray(x, float) - a) / (b - a), 0, 1)
    return t * t * (3 - 2 * t)


# ---------------------------------------------------------------- skeleton line with radii
def skeleton_graph():
    V, R, E = [], [], []

    def add(p, r, parent=None):
        V.append(tuple(map(float, p))); R.append((float(r[0]), float(r[1])))
        i = len(V) - 1
        if parent is not None:
            E.append((parent, i))
        return i

    # spine: half width from the top view, half depth from the side view, centred between back and belly
    s_all = np.r_[np.linspace(.12, 1.0, 5), np.arange(1.25, RG.LEN - .3, .25), RG.LEN - .12]
    spine = []
    for s in s_all:
        a, b = float(RG.A(s)), float(RG.B(s))
        top, bot = b, b * RG.KB
        zc = RG.Z0 + (top - bot) / 2
        g = float(RG.endround(np.array([s]))[0])
        r = (max(a * g, .05), max((top + bot) / 2 * g, .05))
        spine.append(add((-s, 0, zc), r, spine[-1] if spine else None))
    s_arr = s_all

    def spine_at(s):
        return spine[int(np.argmin(np.abs(s_arr - s)))]

    limbs = []
    for leg in RG.LEGS:
        S, Ew, W, P = leg['J']
        k = leg['kind']; side = leg['side']
        sc = RG.SHAPE[k]
        rad = [.62, .44, .30, .22] if k == 'arm' else [.80, .52, .34, .24]
        rad = [r * sc for r in rad]
        root = spine_at(-S[0])
        S_in = S + np.array([0, -side * .35, .15])
        i0 = add(S_in, (rad[0], rad[0]), root)
        i1 = add(S, (rad[0] * .95, rad[0] * .85), i0)
        mid_u = (S + Ew) / 2 + np.array([0, 0, .05])
        i2 = add(mid_u, (rad[0] * .78, rad[0] * .7), i1)            # upper arm / thigh muscle
        i3 = add(Ew, (rad[1] * 1.05, rad[1]), i2)                    # elbow / knee
        mid_l = Ew + (W - Ew) * .35
        i4 = add(mid_l, (rad[1] * 1.02, rad[1] * .95), i3)           # forearm / calf belly
        i5 = add(W, (rad[2], rad[2] * .8), i4)                       # wrist / ankle
        palm = P + np.array([0, 0, -.02])
        i6 = add(palm, (rad[3] * 1.15, rad[3] * .55), i5)            # flat palm
        toes = []
        for t, (b0, t0) in enumerate(leg['toes']):
            d = t0 - b0
            rt = (.105 if k == 'leg' else .095) * (.9 if t in (0, 4) else 1.0)
            j0 = add(b0 + np.array([0, 0, .0]), (rt * 1.1, rt * .8), i6)
            j1 = add(b0 + d * .45 + np.array([0, 0, .05]), (rt * .9, rt * .75), j0)     # knuckle raised
            j2 = add(b0 + d * .85 + np.array([0, 0, .0]), (rt * .7, rt * .6), j1)
            j3 = add(t0 + unit(d) * .07 + np.array([0, 0, -.05]), (rt * .3, rt * .3), j2)  # claw
            toes.append((j0, j1, j2, j3))
        limbs.append(dict(kind=k, side=side, chain=[i0, i1, i2, i3, i4, i5, i6], toes=toes))
    return V, R, E, spine, limbs


def unit(v):
    v = np.asarray(v, float)
    return v / max(np.linalg.norm(v), 1e-9)


def mesh_object(name, P, F):
    me = bpy.data.meshes.new(name)
    me.from_pydata([tuple(map(float, p)) for p in P], [], [tuple(map(int, f)) for f in F])
    me.validate(); me.update()
    ob = bpy.data.objects.new(name, me)
    bpy.context.scene.collection.objects.link(ob)
    return ob


def apply_all(ob):
    bpy.context.view_layer.objects.active = ob
    for o in bpy.context.selected_objects:
        o.select_set(False)
    ob.select_set(True)
    for m in list(ob.modifiers):
        bpy.ops.object.modifier_apply(modifier=m.name)


def build_base(voxel=.035):
    """the body surface (head features included) and the limbs grown with a skin modifier, joined
    into one closed surface by a voxel remesh"""
    V, R, E, spine, limbs = skeleton_graph()
    parts = []
    with contextlib.redirect_stdout(io.StringIO()):
        bp = [p for p in RG.build_parts() if p['key'] == 'body'][0]
    parts.append(mesh_object('body', RG.skin_points(bp['P'], bp['J'], bp['W'], RG.R_nat, RG.T_nat), bp['I']))
    # each limb: its own chain (root inside the flank), grown and subdivided
    for L in limbs:
        idx = L['chain'] + [j for t in L['toes'] for j in t]
        remap = {old: new for new, old in enumerate(idx)}
        Vl = [V[i] for i in idx]
        El = [(remap[a], remap[b]) for a, b in E if a in remap and b in remap]
        me = bpy.data.meshes.new('limb'); me.from_pydata(Vl, El, [])
        ob = bpy.data.objects.new('limb', me); bpy.context.scene.collection.objects.link(ob)
        sk = ob.modifiers.new('skin', 'SKIN'); sk.branch_smoothing = .8
        for i, old in enumerate(idx):
            me.skin_vertices[0].data[i].radius = R[old]
        me.skin_vertices[0].data[0].use_root = True
        sub = ob.modifiers.new('sub', 'SUBSURF'); sub.levels = 2
        apply_all(ob)
        parts.append(ob)
    for o in bpy.context.selected_objects:
        o.select_set(False)
    for o in parts:
        o.select_set(True)
    bpy.context.view_layer.objects.active = parts[0]
    bpy.ops.object.join()
    ob = parts[0]; ob.name = 'gecko'
    rm = ob.modifiers.new('remesh', 'REMESH'); rm.mode = 'VOXEL'; rm.voxel_size = voxel; rm.adaptivity = 0
    apply_all(ob)
    return ob, dict(V=V, R=R, E=E, spine=spine, limbs=limbs)


def build_sdf(sdf_path, voxel=.025):
    """the sculpted field's surface, the toes grown over their bones, joined by a voxel remesh;
    the eyeballs as their own objects"""
    D = np.load(sdf_path)
    ob = mesh_object('gecko', D['V'], D['F'])
    V, R, E, spine, limbs = skeleton_graph()
    toes = []
    for L in limbs:
        for t in L['toes']:
            idx = [L['chain'][-1]] + list(t)
            me = bpy.data.meshes.new('toe'); me.from_pydata([V[i] for i in idx], [(0, 1), (1, 2), (2, 3), (3, 4)], [])
            o = bpy.data.objects.new('toe', me); bpy.context.scene.collection.objects.link(o)
            sk = o.modifiers.new('skin', 'SKIN')
            for i, old in enumerate(idx):
                me.skin_vertices[0].data[i].radius = R[old] if i else (R[t[0]][0] * 1.2, R[t[0]][1])
            me.skin_vertices[0].data[0].use_root = True
            sub = o.modifiers.new('sub', 'SUBSURF'); sub.levels = 2
            apply_all(o)
            toes.append(o)
    for o in bpy.context.selected_objects:
        o.select_set(False)
    for o in [ob] + toes:
        o.select_set(True)
    bpy.context.view_layer.objects.active = ob
    bpy.ops.object.join()
    rm = ob.modifiers.new('remesh', 'REMESH'); rm.mode = 'VOXEL'; rm.voxel_size = voxel; rm.adaptivity = 0
    apply_all(ob)
    eyes = []
    for c, out in zip(D['eye_c'], D['eye_out']):
        bpy.ops.mesh.primitive_uv_sphere_add(segments=48, ring_count=32, radius=.44, location=tuple(map(float, c)))
        e = bpy.context.active_object; e.name = 'eye'
        e.rotation_mode = 'QUATERNION'
        e.rotation_quaternion = Vector(tuple(map(float, out))).to_track_quat('Z', 'Y')
        bpy.ops.object.shade_smooth()
        eyes.append(e)
    return ob, eyes


# ---------------------------------------------------------------- viewing
def setup_render():
    sc = bpy.context.scene
    sc.render.engine = 'CYCLES'; sc.cycles.samples = 16; sc.cycles.device = 'CPU'
    sc.render.resolution_x = 800; sc.render.resolution_y = 560
    sc.render.film_transparent = False
    w = bpy.data.worlds.new('w'); sc.world = w
    w.use_nodes = True
    w.node_tree.nodes['Background'].inputs[0].default_value = (.82, .82, .82, 1)
    w.node_tree.nodes['Background'].inputs[1].default_value = .9
    sun = bpy.data.objects.new('sun', bpy.data.lights.new('sun', 'SUN'))
    sun.data.energy = 3.0; sun.rotation_euler = (math.radians(35), math.radians(-20), math.radians(30))
    sc.collection.objects.link(sun)
    cam = bpy.data.objects.new('cam', bpy.data.cameras.new('cam'))
    cam.data.lens = 70
    sc.collection.objects.link(cam); sc.camera = cam
    return cam


def clay(ob):
    m = bpy.data.materials.new('clay'); m.use_nodes = True
    b = m.node_tree.nodes['Principled BSDF']
    b.inputs['Base Color'].default_value = (.75, .6, .4, 1)
    b.inputs['Roughness'].default_value = .55
    ob.data.materials.clear(); ob.data.materials.append(m)


def shoot(cam, name, d, target=(-11, 0, 1.5), dist=48):
    if name.startswith('h_'):
        target, dist = (-2.2, 0, 2.6), 15
    if name.startswith('z_'):
        target, dist = tuple(float(v) for v in os.environ['ZT'].split(',')), 12
    v = Vector(d).normalized()
    t = Vector(target)
    cam.location = t + v * dist
    cam.rotation_euler = (t - cam.location).to_track_quat('-Z', 'Y').to_euler()
    bpy.context.scene.render.filepath = os.path.join(OUT, name + '.png')
    bpy.ops.render.render(write_still=True)


VIEWS = {'side': (0, 1, .12), 'top': (0, 0.001, 1), 'front': (1, .25, .3), 'q34': (.7, .8, .55),
         'back34': (-.7, -.7, .6), 'far': (0, -1, .12),
         'h_side': (0, 1, .1), 'h_front': (1, .15, .25), 'h_top': (0, .001, 1), 'h_q34': (.6, .7, .4),
         'z_side': (0, 1, .15), 'z_top': (0, .001, 1), 'z_q34': (-.5, .7, .6)}


# ---------------------------------------------------------------- export for the texture bake / glTF
def auto_weights(ob):
    """Blender's automatic (bone heat) weights for the gecko's skeleton in the standing pose;
    top four joints per vertex"""
    names, parent = RG.SK.names, RG.SK.parent
    T = RG.T_nat
    arm = bpy.data.armatures.new('rig'); ao = bpy.data.objects.new('rig', arm)
    bpy.context.scene.collection.objects.link(ao)
    for o in bpy.context.selected_objects:
        o.select_set(False)
    bpy.context.view_layer.objects.active = ao; ao.select_set(True)
    bpy.ops.object.mode_set(mode='EDIT')
    kids = {j: [k for k in range(len(names)) if parent[k] == j] for j in range(len(names))}
    for j, n in enumerate(names):
        b = arm.edit_bones.new(n)
        h = T[j]
        if kids[j]:
            t = np.mean([T[k] for k in kids[j]], 0)
        else:
            p = parent[j]
            d = h - T[p] if p >= 0 else np.array([-1.0, 0, 0])
            t = h + d / max(np.linalg.norm(d), 1e-6) * min(.4, max(np.linalg.norm(d), .1))
        if np.linalg.norm(t - h) < .02:
            t = h + np.array([0, 0, .05])
        b.head = Vector(tuple(map(float, h))); b.tail = Vector(tuple(map(float, t)))
    for j, n in enumerate(names):
        if parent[j] >= 0:
            arm.edit_bones[n].parent = arm.edit_bones[names[parent[j]]]
    bpy.ops.object.mode_set(mode='OBJECT')
    for g in list(ob.vertex_groups):
        if g.name != 'eye':
            ob.vertex_groups.remove(g)
    ob.select_set(True); ao.select_set(True); bpy.context.view_layer.objects.active = ao
    bpy.ops.object.parent_set(type='ARMATURE_AUTO')
    gi = {g.index: g.name for g in ob.vertex_groups}
    jid = {n: j for j, n in enumerate(names)}
    nV = len(ob.data.vertices)
    WJ = np.zeros((nV, 4), np.int64); WW = np.zeros((nV, 4))
    for v in ob.data.vertices:
        gs = sorted([(g.weight, jid[gi[g.group]]) for g in v.groups if gi[g.group] in jid and g.weight > 1e-4], reverse=True)[:4]
        for k, (w, j) in enumerate(gs):
            WJ[v.index, k] = j; WW[v.index, k] = w
    print('auto weights: vertices without weight', int((WW.sum(1) == 0).sum()))
    ob.parent = None
    for m in list(ob.modifiers):
        ob.modifiers.remove(m)
    bpy.data.objects.remove(ao)
    for o in bpy.context.selected_objects:
        o.select_set(False)
    ob.select_set(True); bpy.context.view_layer.objects.active = ob
    return WJ, WW



def bake_attr(ob, img, socket):
    """bake a geometry attribute (Position or Normal, object space) into a float image over the UVs"""
    mat = ob.data.materials[0]
    nt = mat.node_tree
    for n in list(nt.nodes):
        nt.nodes.remove(n)
    geo = nt.nodes.new('ShaderNodeNewGeometry'); em = nt.nodes.new('ShaderNodeEmission')
    outn = nt.nodes.new('ShaderNodeOutputMaterial'); tex = nt.nodes.new('ShaderNodeTexImage')
    tex.image = img; nt.nodes.active = tex
    nt.links.new(geo.outputs[socket], em.inputs['Color']); em.inputs['Strength'].default_value = 1
    nt.links.new(em.outputs[0], outn.inputs['Surface'])
    bpy.context.scene.cycles.samples = 1
    bpy.context.scene.render.bake.margin = 0
    bpy.ops.object.bake(type='EMIT')
    return np.array(img.pixels[:], np.float32).reshape(img.size[1], img.size[0], 4)


def export(ob, eyes, tris, size, path):
    # every object one mesh: the eyeballs keep their own vertices, marked by a vertex group
    for e in eyes:
        bpy.context.view_layer.objects.active = e
        e.select_set(True)
        bpy.ops.object.transform_apply(location=True, rotation=True, scale=True)
        g = e.vertex_groups.new(name='eye'); g.add(list(range(len(e.data.vertices))), 1.0, 'REPLACE')
    dec = ob.modifiers.new('dec', 'DECIMATE'); dec.ratio = min(1.0, tris / (2 * len(ob.data.polygons)))
    apply_all(ob)
    ob.vertex_groups.new(name='eye')
    for o in bpy.context.selected_objects:
        o.select_set(False)
    for o in [ob] + eyes:
        o.select_set(True)
    bpy.context.view_layer.objects.active = ob
    bpy.ops.object.join()
    bpy.ops.object.mode_set(mode='EDIT'); bpy.ops.mesh.select_all(action='SELECT')
    bpy.ops.mesh.quads_convert_to_tris()
    bpy.ops.uv.smart_project(angle_limit=math.radians(60), island_margin=.004, area_weight=0.0)
    bpy.ops.uv.pack_islands(margin=.003)
    bpy.ops.object.mode_set(mode='OBJECT')
    bpy.ops.object.shade_smooth()
    m = bpy.data.materials.new('bake'); m.use_nodes = True
    ob.data.materials.clear(); ob.data.materials.append(m)
    weights = auto_weights(ob)
    sc = bpy.context.scene; sc.render.engine = 'CYCLES'; sc.cycles.device = 'CPU'
    ob.select_set(True); bpy.context.view_layer.objects.active = ob
    img = bpy.data.images.new('bake', size, size, alpha=True, float_buffer=True)
    img.colorspace_settings.name = 'Non-Color'
    Pimg = bake_attr(ob, img, 'Position')
    Nimg = bake_attr(ob, img, 'Normal')
    me = ob.data
    nV = len(me.vertices)
    co = np.zeros(nV * 3); me.vertices.foreach_get('co', co); co = co.reshape(-1, 3)
    loops = np.zeros(len(me.loops), np.int64); me.loops.foreach_get('vertex_index', loops)
    uv = np.zeros(len(me.loops) * 2); me.uv_layers.active.data.foreach_get('uv', uv); uv = uv.reshape(-1, 2)
    me.calc_loop_triangles() if hasattr(me, 'calc_loop_triangles') else None
    nl = np.zeros(len(me.loops) * 3)
    try:
        me.corner_normals.foreach_get('vector', nl)
    except AttributeError:
        me.loops.foreach_get('normal', nl)
    nl = nl.reshape(-1, 3)
    eg = ob.vertex_groups['eye'].index
    is_eye = np.array([any(g.group == eg and g.weight > .5 for g in v.groups) for v in me.vertices])
    # glTF vertices: one per (position, uv) pair
    key = np.round(np.c_[loops, uv * 1e5]).astype(np.int64)
    uniq, inv = np.unique(key, axis=0, return_inverse=True)
    inv = inv.ravel()
    first = np.zeros(len(uniq), np.int64); first[inv[::-1]] = np.arange(len(loops))[::-1]
    Nv = np.zeros((len(uniq), 3)); np.add.at(Nv, inv, nl)
    Nv /= np.maximum(np.linalg.norm(Nv, axis=1, keepdims=True), 1e-9)
    F = inv.reshape(-1, 3)
    np.savez_compressed(path, P=co[loops[first]], N=Nv, UV=uv[first], F=F, eye=is_eye[loops[first]],
                        Pimg=Pimg, Nimg=Nimg, WJ=weights[0][loops[first]], WW=weights[1][loops[first]], eye_c=np.load(os.environ.get('SDF', os.path.join(OUT, 'sdf.npz')))['eye_c'])
    print('export', len(uniq), 'verts', len(F), 'tris')


if __name__ == '__main__':
    bpy.ops.wm.read_factory_settings(use_empty=True)
    ob, eyes = build_sdf(os.environ.get('SDF', os.path.join(OUT, 'sdf.npz')), float(os.environ.get('REMESH', .025)))
    print('mesh', len(ob.data.vertices), 'verts', len(ob.data.polygons), 'faces')
    clay(ob)
    for e in eyes:
        m = bpy.data.materials.new('eye'); m.use_nodes = True
        m.node_tree.nodes['Principled BSDF'].inputs['Base Color'].default_value = (.05, .05, .05, 1)
        m.node_tree.nodes['Principled BSDF'].inputs['Roughness'].default_value = .1
        e.data.materials.append(m)
    if os.environ.get('EXPORT'):
        export(ob, eyes, int(os.environ.get('TRIS', 160000)), int(os.environ.get('TEX', 2048)), os.path.join(OUT, 'final.npz'))
        sys.exit(0)
    cam = setup_render()
    for n in (os.environ.get('VIEWS') or 'side,top,front,q34').split(','):
        shoot(cam, n, VIEWS[n])
    bpy.ops.wm.save_as_mainfile(filepath=os.path.join(OUT, 'gecko.blend'))
