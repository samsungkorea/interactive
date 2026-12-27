"""the skeleton: bones, skin weights and two loops (idle, walk), then the web GLB.
Trunk weights run along the sculpt's own axis, limb weights along the limb's segments; the feet are placed first and the
legs solved to reach them, so a foot on the ground stays where it is.  Duty factor 0.64: Russell & Higham 2009."""
import bpy, os, math
import numpy as np
from mathutils import Matrix, Quaternion, Vector
import sculpt as S
OUT = os.environ.get('OUT', '/tmp/gecko'); GLB = os.environ['GLB']
bpy.ops.wm.open_mainfile(filepath=OUT + '/model.blend'); sc = bpy.context.scene; sc.render.fps = 30
obs = [o for o in sc.collection.objects if o.type == 'MESH']; lo = bpy.data.objects['leopard_gecko']
ss = S.sstep
HEAD, NAPE = .93, np.array([-4.6, .01, 2.18])                       # as in export.py
fin = lambda p: (np.asarray(p, float) + [10.2, 0, 0]) * .01
Rz = lambda a: np.array([[math.cos(a), -math.sin(a), 0], [math.sin(a), math.cos(a), 0], [0, 0, 1]])
def rot(ax, a):
    x, y, z = ax / np.linalg.norm(ax); c, s = math.cos(a), math.sin(a); K = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]]); return np.eye(3) + s * K + (1 - c) * K @ K
rad = math.radians

# ---------------------------------------------------------------- bones: name -> parent, joint, end (sculpt cm)
at = lambda s: S.frame(s)[0]
nape = NAPE + (at(3.7) - NAPE) * HEAD; nose = NAPE + (at(.4) - NAPE) * HEAD
B = {'hips': (None, at(10.9), at(9.4)), 'spine': ('hips', at(9.4), at(7.4)), 'chest': ('spine', at(7.4), at(5.0)), 'neck': ('chest', at(5.0), nape), 'head': ('neck', nape, nose),
     'breath': ('spine', at(8.6), at(7.6))}
TJ = [11.7, 12.8, 13.9, 15.0, 16.1, 17.2, 18.3, 19.3, 20.25]
for k in range(8): B[f'tail{k + 1}'] = ('hips' if k == 0 else f'tail{k}', at(TJ[k]), at(TJ[k + 1]))
LN = ['arm_L', 'arm_R', 'leg_L', 'leg_R']
for n, m in zip(LN, S.LIMBS):
    J = m['J']; B[n + '_upper'] = ('chest' if n[0] == 'a' else 'hips', J[0], J[1]); B[n + '_lower'] = (n + '_upper', J[1], J[2]); B[n + '_foot'] = (n + '_lower', J[2], J[3])
    for k, p in enumerate(S.toe_paths(m)): B[f'{n}_toe{k + 1}'] = (n + '_foot', p[0], p[3])
B['jaw'] = ('head', S.place(2.85, 0, 0, S.mouth_z(2.85) - float(S._zs(2.85))), S.place(.5, 0, 0, S.mouth_z(.5) - float(S._zs(.5)) - .15)); B['jaw'] = ('head', *[NAPE + (p - NAPE) * HEAD for p in B['jaw'][1:]]); h_ = S.place(2.9, 0, 0, -.55); B['throat'] = ('head', NAPE + (h_ - NAPE) * HEAD, NAPE + (h_ + [.8, 0, 0] - NAPE) * HEAD); B['gular'] = ('jaw', *B['throat'][1:])      # last: the trunk's bones are counted from the front
arm = bpy.data.objects.new('skeleton', bpy.data.armatures.new('skeleton')); sc.collection.objects.link(arm)
bpy.context.view_layer.objects.active = arm; bpy.ops.object.mode_set(mode='EDIT')
for n, (p, a, b) in B.items():
    eb = arm.data.edit_bones.new(n); eb.head, eb.tail = fin(a), fin(b); eb.parent = arm.data.edit_bones[p] if p else None
bpy.ops.object.mode_set(mode='OBJECT')
M = {n: np.array(arm.data.bones[n].matrix_local.to_3x3()) for n in B}; names = list(B); ix = {n: i for i, n in enumerate(names)}

# ---------------------------------------------------------------- weights
nv = len(lo.data.vertices); P = np.empty(nv * 3, 'f4'); lo.data.attributes['rest'].data.foreach_get('vector', P); P = P.reshape(-1, 3).astype(float)
W = np.zeros((nv, len(B)))
s, _, y, z, _ = S.axis_coords(P)
chain = ['head', 'neck', 'chest', 'spine', 'hips'] + [f'tail{k + 1}' for k in range(8)]
cut = [(3.75, .55), (5.0, .8), (7.4, 1.2), (9.4, 1.2), (11.7, .7)] + [(c, .55) for c in TJ[1:8]]
left = np.ones(nv)
for n, (c, h) in zip(chain, cut): t = ss(c - h, c + h, s); W[:, ix[n]] = left * (1 - t); left = left * t
W[:, ix[chain[-1]]] = left
br = .6 * np.exp(-((s - 8.1) / 1.5) ** 2); W *= (1 - br)[:, None]; W[:, ix['breath']] = br
dt = S.trunk(P); seg = lambda a, b: S.cone(P, a, b, 0, 0)
dl = np.stack([np.min([seg(*q) for q in ((m['J'][0], m['J'][1]), (m['J'][1], m['J'][2]), (m['J'][2], m['J'][3]))] + [seg(p[0], p[3]) for p in S.toe_paths(m)], 0) for m in S.LIMBS], 1)
who = dl.argmin(1)
for k, (n, m) in enumerate(zip(LN, S.LIMBS)):
    J = m['J']; near = (who == k) & (dl[:, k] < 1.0)
    out = np.einsum('ij,j->i', P - J[0], S.unit(J[1] - J[0]))                                     # how far out along the upper limb
    w = near * ss(.03, .42, dt) * ss(.0, .7, out); w = np.maximum(w, near * (dt > .45))
    def past(a, b, c, h): return ss(-h, h, (P - b) @ S.unit(S.unit(b - a) + S.unit(c - b)))
    e1 = past(J[0], J[1], J[2], .30); e2 = past(J[1], J[2], J[3], .16) * e1
    L = {'_upper': 1 - e1, '_lower': e1 - e2}; toes = S.toe_paths(m); dd = np.stack([seg(p[0], p[3]) for p in toes], 1); q = dd.argmin(1); foot = e2.copy()
    for j, p in enumerate(toes):
        t = e2 * (q == j) * ss(-.02, .26, (P - p[0]) @ S.unit(p[3] - p[0])); L[f'_toe{j + 1}'] = t; foot = foot - t
    L['_foot'] = foot; W *= (1 - w)[:, None]
    for t, v in L.items(): W[:, ix[n + t]] += w * v
ed = np.empty(len(lo.data.edges) * 2, 'i4'); lo.data.edges.foreach_get('vertices', ed); ed = ed.reshape(-1, 2)
from scipy.sparse import coo_matrix
A = coo_matrix((np.ones(len(ed) * 2), (np.r_[ed[:, 0], ed[:, 1]], np.r_[ed[:, 1], ed[:, 0]])), shape=(nv, nv)).tocsr(); A = A.multiply(1 / np.maximum(np.asarray(A.sum(1)), 1)).tocsr()
for _ in range(10): W = .5 * W + .5 * (A @ W)
q = np.empty(nv, 'f4'); lo.data.attributes['with_jaw'].data.foreach_get('value', q); W[:, ix['jaw']] = W[:, ix['head']] * q; W[:, ix['head']] *= 1 - q; g_ = np.empty(nv, 'f4'); lo.data.attributes['with_throat'].data.foreach_get('value', q); lo.data.attributes['with_gular'].data.foreach_get('value', g_); on = 1 - ss(.0, .25, W[:, [i for i, n in enumerate(names) if n[:4] in ('arm_', 'leg_')]].sum(1)); q *= on; g_ *= on; W *= (1 - q - g_)[:, None]; W[:, ix['throat']], W[:, ix['gular']] = q, g_      # mouth.py says what hangs on the jaw
W[W < np.sort(W, 1)[:, [-4]]] = 0; W /= W.sum(1, keepdims=True)
for o in obs:
    gs = {n: o.vertex_groups.new(name=n) for n in (names if o is lo else ['head'])}
    if o is lo:
        for i, n in enumerate(names):
            for v in np.nonzero(W[:, i] > .002)[0]: gs[n].add([int(v)], float(W[v, i]), 'REPLACE')
        o.data.attributes.remove(o.data.attributes['rest']); o.data.attributes.remove(o.data.attributes['with_throat']); o.data.attributes.remove(o.data.attributes['with_gular']); o.data.attributes.remove(o.data.attributes['with_jaw'])
    elif o.name == 'mouth':
        gs['jaw'] = o.vertex_groups.new(name='jaw')
        for v, a in enumerate(o.data.attributes['with_jaw'].data): gs['head'].add([v], 1 - a.value, 'REPLACE'); gs['jaw'].add([v], a.value, 'REPLACE')
        o.data.attributes.remove(o.data.attributes['with_jaw'])
    else: gs['head'].add(list(range(len(o.data.vertices))), 1, 'REPLACE')
    o.parent = arm; o.modifiers.new('skeleton', 'ARMATURE').object = arm

# ---------------------------------------------------------------- posing: world rotations from the rest pose, legs solved to the feet
J0 = {n: np.array(B[n][1], float) for n in B}
def frame2(u, n): u = S.unit(u); n = S.unit(n); return np.stack([u, n, np.cross(u, n)], 1)
def solve(R, off, feet):
    """R: world rotation of the trunk's bones, off: shift of the hips, feet: per limb (palm, turn, heel lift, toe curl, knee direction)"""
    pos = {'hips': J0['hips'] + off}
    def place(n): p = B[n][0]; pos[n] = pos[p] + R[p] @ (J0[n] - J0[p])
    for n in list(B)[1:14]:
        R.setdefault(n, R.get(B[n][0])); place(n)
    for n, m, (H, turn, lift, curl, pole) in zip(LN, S.LIMBS, feet):
        J = m['J']; g = B[n + '_upper'][0]; pos[n + '_upper'] = Sh = pos[g] + R[g] @ (J[0] - J0[g])
        th = rad(m['fan']) * m['side']; fw = np.array([math.cos(th), math.sin(th), 0]); ax = np.array([-fw[1], fw[0], 0])
        F = Rz(turn) @ rot(ax, lift); Wr = H + F @ (J[2] - J[3])
        a, b = np.linalg.norm(J[1] - J[0]), np.linalg.norm(J[2] - J[1]); v = Wr - Sh; d = np.linalg.norm(v); u = v / d
        if d > (a + b) * .985: d = (a + b) * .985
        c = (a * a + d * d - b * b) / (2 * a * d); pl = pole - u * (pole @ u); El = Sh + a * (u * c + S.unit(pl) * math.sqrt(max(0, 1 - c * c)))
        n0 = np.cross(J[1] - J[0], J[2] - J[1]); n1 = np.cross(El - Sh, Wr - El)
        R[n + '_upper'] = frame2(El - Sh, n1) @ frame2(J[1] - J[0], n0).T; R[n + '_lower'] = frame2(Wr - El, n1) @ frame2(J[2] - J[1], n0).T; R[n + '_foot'] = F
        for k in range(5): R[f'{n}_toe{k + 1}'] = Rz(turn) @ rot(ax, curl)
    R['jaw'] = R['throat'] = R['gular'] = R['head']; return R
rest_pole = [(m['J'][1] - m['J'][0]) - S.unit(m['J'][2] - m['J'][0]) * ((m['J'][1] - m['J'][0]) @ S.unit(m['J'][2] - m['J'][0])) for m in S.LIMBS]
def idle(t):                                              # t 0..1 over six seconds
    w = 2 * math.pi * t; R = {n: np.eye(3) for n in chain}; k = math.sin(w)
    R['chest'] = Rz(rad(.8) * k); R['neck'] = Rz(rad(3) * k); R['head'] = Rz(rad(7) * math.sin(w - .3)) @ rot(np.array([0, 1., 0]), rad(-1.5) * math.sin(2 * w))
    for i in range(8): R[f'tail{i + 1}'] = Rz(rad(1.1) * i * math.sin(w - .45 * i))
    return solve(R, np.zeros(3), [(m['J'][3], 0, 0, 0, p) for m, p in zip(S.LIMBS, rest_pole)]), np.zeros(3), 1 + .035 * (.5 - .5 * math.cos(3 * w))
DUTY, HALF, PH = .64, 1.2, {'leg_L': 0, 'arm_L': .42, 'leg_R': .5, 'arm_R': .92}
def walk(t):
    w = 2 * math.pi * t; c = lambda ph: math.cos(w - 2 * math.pi * ph)
    yaw = {'hips': -11 * c(0), 'chest': -9 * c(.42), 'neck': -4 * c(.45), 'head': -1.5 * c(.5)}; yaw['spine'] = .5 * (yaw['hips'] + yaw['chest'])
    R = {n: Rz(rad(v)) for n, v in yaw.items()}; R['hips'] = R['hips'] @ rot(np.array([1., 0, 0]), rad(2) * c(.3))
    for i in range(8): R[f'tail{i + 1}'] = Rz(rad(-(11 + 1.6 * i) * math.cos(w - .42 * (i + 1))))
    # keep the middle of the trunk on the line of travel
    a = J0['hips']; b = a + R['hips'] @ (J0['spine'] - a); d = b + R['spine'] @ (J0['chest'] - J0['spine']); e = d + R['chest'] @ (J0['neck'] - J0['chest'])
    off = np.array([0, -(np.mean([a[1], b[1], d[1], e[1]]) - np.mean([J0[n][1] for n in ('hips', 'spine', 'chest', 'neck')])), .10 + .05 * math.cos(2 * w)]); feet = []
    for n, m in zip(LN, S.LIMBS):
        p = (t - PH[n]) % 1; sd = m['side']; fore = n[0] == 'a'; x0, y0 = (-4.55, 2.30) if fore else (-10.35, 2.40); up = 0; curl = 0
        if p < DUTY: x = HALF - 2 * HALF * p / DUTY; k = ss(.62, 1, p / DUTY); lift = rad(42) * k
        else:
            q = (p - DUTY) / (1 - DUTY); x = -HALF + 2 * HALF * ss(-.12, 1.0, q) - 2 * HALF * ss(-.12, 1.0, 0) * (1 - q); up = .62 * math.sin(math.pi * q ** .85); lift = rad(42) * (1 - ss(0, .75, q)) - rad(12) * math.sin(math.pi * q) * q
            curl = rad(38) * math.sin(math.pi * min(1, q * 1.25)) - rad(10) * ss(.6, .85, q) * ss(1, .85, q)
        head_ = rad(30 if fore else 36) * sd; pole = np.array([-.75, .65 * sd, .75]) if fore else np.array([.8, .75 * sd, .5])
        feet.append((np.array([x0 + x, sd * (y0 + .12 * up), m['J'][3][2] + up]), head_ - rad(m['fan']) * sd, lift, curl, pole))
    return solve(R, off, feet), off, 1.015
if __name__ == '__main__':
    for pb in arm.pose.bones: pb.rotation_mode = 'QUATERNION'
    ad = arm.animation_data_create()
    def bake(name, fn, n):
        ad.action = bpy.data.actions.new(name); prev = {}
        for f in range(n + 1):
            R, off, br_ = fn(f / n)
            for b in names:
                p = B[b][0]; D = R[p].T @ R[b] if p else R[b]; q = Matrix((M[b].T @ D @ M[b]).tolist()).to_quaternion(); pb = arm.pose.bones[b]
                if b in prev and q.dot(prev[b]) < 0: q.negate()
                prev[b] = q; pb.rotation_quaternion = q; pb.keyframe_insert('rotation_quaternion', frame=f)
            pb = arm.pose.bones['hips']; pb.location = Vector(M['hips'].T @ off * .01); pb.keyframe_insert('location', frame=f)
            pb = arm.pose.bones['breath']; pb.scale = (br_, 1, br_); pb.keyframe_insert('scale', frame=f)
        a = ad.action; ad.action = None; tr = ad.nla_tracks.new(); tr.name = name; tr.strips.new(name, 0, a); tr.mute = False
    bake('idle', idle, 180); bake('walk', walk, 30)
    for o in obs:
        k = o.data.shape_keys
        if k and k.animation_data and k.animation_data.action: a = k.animation_data.action; k.animation_data.action = None; tr = k.animation_data.nla_tracks.new(); tr.name = 'blink'; tr.strips.new('blink', 1, a)
    for pb in arm.pose.bones: pb.matrix_basis = Matrix()
    bpy.ops.object.select_all(action='SELECT')
    bpy.ops.export_scene.gltf(filepath=GLB, export_format='GLB', use_selection=True, export_image_format='JPEG', export_jpeg_quality=88, export_animations=True, export_animation_mode='NLA_TRACKS', export_force_sampling=True,
                              export_optimize_animation_size=False, export_morph=True, export_morph_normal=True, export_rest_position_armature=True, export_influence_nb=4)
    print('tris', len(lo.data.polygons), 'bones', len(B), os.path.getsize(GLB) // 1024, 'KB')
