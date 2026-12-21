"""GLB writer for the rigged gecko: one skinned mesh, a skeleton, the photo pose as an animation."""
import io, json, struct
import numpy as np
from PIL import Image

AXES = np.array([[1, 0, 0], [0, 0, 1], [0, -1, 0]], float)     # model (X, Y, Z up) -> glTF (X, Y up, Z)


def quat(R):
    """rotation matrix -> quaternion (x, y, z, w)"""
    m = R
    t = np.trace(m)
    if t > 0:
        s = np.sqrt(t + 1) * 2
        w, x, y, z = .25 * s, (m[2, 1] - m[1, 2]) / s, (m[0, 2] - m[2, 0]) / s, (m[1, 0] - m[0, 1]) / s
    elif m[0, 0] > m[1, 1] and m[0, 0] > m[2, 2]:
        s = np.sqrt(1 + m[0, 0] - m[1, 1] - m[2, 2]) * 2
        w, x, y, z = (m[2, 1] - m[1, 2]) / s, .25 * s, (m[0, 1] + m[1, 0]) / s, (m[0, 2] + m[2, 0]) / s
    elif m[1, 1] > m[2, 2]:
        s = np.sqrt(1 + m[1, 1] - m[0, 0] - m[2, 2]) * 2
        w, x, y, z = (m[0, 2] - m[2, 0]) / s, (m[0, 1] + m[1, 0]) / s, .25 * s, (m[1, 2] + m[2, 1]) / s
    else:
        s = np.sqrt(1 + m[2, 2] - m[0, 0] - m[1, 1]) * 2
        w, x, y, z = (m[1, 0] - m[0, 1]) / s, (m[0, 2] + m[2, 0]) / s, (m[1, 2] + m[2, 1]) / s, .25 * s
    q = np.array([x, y, z, w])
    return q / np.linalg.norm(q)


def img_bytes(arr, fmt, **kw):
    im = Image.fromarray((np.clip(arr, 0, 1) * 255 + .5).astype(np.uint8))
    b = io.BytesIO()
    im.save(b, fmt, **kw)
    return b.getvalue()


def write(path, names, parent, bind, poses, P, N, UV, I, J, W, images, origin, scale=.01, morph=None):
    """bind: joint pivots in the bind pose (model cm, bind rotations identity).
    poses: {name: (R world, T world)}, the first one is the nodes' own (default) pose.
    Vertices P, N in the bind pose. origin: model point that becomes the glTF origin.
    morph: optional (pose name, dP, dN): a corrective shape (bind-pose offsets) that the named pose's
    animation blends in as it plays."""
    o = np.asarray(origin, float)
    to_g = lambda p: ((np.asarray(p) - o) * scale) @ AXES.T
    rot_g = lambda R: AXES @ R @ AXES.T
    nJ = len(names)
    blob = bytearray(); views, accs = [], []

    def view(data, target=None):
        while len(blob) % 4:
            blob.append(0)
        off = len(blob); blob.extend(data)
        v = {'buffer': 0, 'byteOffset': off, 'byteLength': len(data)}
        if target:
            v['target'] = target
        views.append(v); return len(views) - 1

    def acc(arr, typ, comp, target=None, minmax=False):
        a = {'bufferView': view(arr.tobytes(), target), 'componentType': comp, 'count': len(arr), 'type': typ}
        if minmax:
            a['min'] = arr.min(0).tolist(); a['max'] = arr.max(0).tolist()
        accs.append(a); return len(accs) - 1

    # vertex data
    Pg = to_g(P).astype(np.float32)
    Ng = (N @ AXES.T).astype(np.float32)
    Ng /= np.linalg.norm(Ng, axis=1, keepdims=True)
    J4 = np.zeros((len(P), 4), np.uint16); W4 = np.zeros((len(P), 4), np.float32)
    J4[:, :J.shape[1]] = J; W4[:, :W.shape[1]] = W
    W4 /= W4.sum(1, keepdims=True)
    attrs = {'POSITION': acc(Pg, 'VEC3', 5126, 34962, True), 'NORMAL': acc(Ng, 'VEC3', 5126, 34962),
             'TEXCOORD_0': acc(UV.astype(np.float32), 'VEC2', 5126, 34962),
             'JOINTS_0': acc(J4, 'VEC4', 5123, 34962), 'WEIGHTS_0': acc(W4, 'VEC4', 5126, 34962)}
    ind = acc(I.astype(np.uint32).ravel(), 'SCALAR', 5125, 34963)
    targets = None
    if morph is not None:
        dPg = ((np.asarray(morph[1]) * scale) @ AXES.T).astype(np.float32)
        dNg = (np.asarray(morph[2]) @ AXES.T).astype(np.float32)
        targets = [{'POSITION': acc(dPg, 'VEC3', 5126, 34962, True), 'NORMAL': acc(dNg, 'VEC3', 5126, 34962)}]

    # joints: bind rotations identity, so inverse bind = translation by -pivot
    Bg = to_g(bind)
    ibm = np.tile(np.eye(4, dtype=np.float32), (nJ, 1, 1))
    ibm[:, :3, 3] = -Bg
    ibm_acc = acc(np.ascontiguousarray(ibm.transpose(0, 2, 1)).reshape(nJ, 16), 'MAT4', 5126)

    def locals_of(R, T):
        Rg = np.array([rot_g(r) for r in R]); Tg = to_g(T)
        Lr, Lt = [], []
        for j in range(nJ):
            p = parent[j]
            if p < 0:
                Lr.append(Rg[j]); Lt.append(Tg[j])
            else:
                Lr.append(Rg[p].T @ Rg[j]); Lt.append(Rg[p].T @ (Tg[j] - Tg[p]))
        return [quat(r) for r in Lr], Lt

    pose_names = list(poses)
    q0, t0 = locals_of(*poses[pose_names[0]])
    nodes = [{'name': 'gecko', 'mesh': 0, 'skin': 0}]
    for j in range(nJ):
        nodes.append({'name': names[j], 'rotation': [float(x) for x in q0[j]], 'translation': [float(x) for x in t0[j]]})
    for j in range(nJ):
        ch = [k + 1 for k in range(nJ) if parent[k] == j]
        if ch:
            nodes[j + 1]['children'] = ch
    roots = [j + 1 for j in range(nJ) if parent[j] < 0]
    animations = []
    for nm in pose_names[1:]:
        q1, t1 = locals_of(*poses[nm])
        tin = acc(np.array([0, 1], np.float32), 'SCALAR', 5126, minmax=True)
        samplers, channels = [], []
        for j in range(nJ):
            qa = np.array([q0[j], q1[j]], np.float32)
            if np.dot(qa[0], qa[1]) < 0:
                qa[1] = -qa[1]
            samplers.append({'input': tin, 'output': acc(qa, 'VEC4', 5126), 'interpolation': 'LINEAR'})
            channels.append({'sampler': len(samplers) - 1, 'target': {'node': j + 1, 'path': 'rotation'}})
            ta = np.array([t0[j], t1[j]], np.float32)
            samplers.append({'input': tin, 'output': acc(ta, 'VEC3', 5126), 'interpolation': 'LINEAR'})
            channels.append({'sampler': len(samplers) - 1, 'target': {'node': j + 1, 'path': 'translation'}})
        if morph is not None and morph[0] == nm:
            samplers.append({'input': tin, 'output': acc(np.array([0, 1], np.float32), 'SCALAR', 5126), 'interpolation': 'LINEAR'})
            channels.append({'sampler': len(samplers) - 1, 'target': {'node': 0, 'path': 'weights'}})
        animations.append({'name': nm, 'samplers': samplers, 'channels': channels})

    imgs = [{'bufferView': view(b), 'mimeType': m} for b, m in images]
    gltf = {
        'asset': {'version': '2.0', 'generator': 'rig_gecko.py'},
        'extensionsUsed': ['KHR_materials_specular'],
        'scene': 0, 'scenes': [{'nodes': [0] + roots}],
        'nodes': nodes,
        'skins': [{'joints': list(range(1, nJ + 1)), 'inverseBindMatrices': ibm_acc, 'skeleton': roots[0]}],
        'meshes': [dict({'name': 'gecko', 'primitives': [dict({'attributes': attrs, 'indices': ind, 'material': 0},
                                                              **({'targets': targets} if targets else {}))]},
                        **({'weights': [0.0], 'extras': {'targetNames': ['photo_fit']}} if targets else {}))],
        'materials': [{'name': 'skin',
                       'pbrMetallicRoughness': {'baseColorTexture': {'index': 0}, 'metallicFactor': 0.0,
                                                'roughnessFactor': 1.0, 'metallicRoughnessTexture': {'index': 2}},
                       'normalTexture': {'index': 1, 'scale': 1.0},
                       'extensions': {'KHR_materials_specular': {'specularFactor': 0.25}}}],
        'textures': [{'source': i, 'sampler': 0} for i in range(len(imgs))],
        'samplers': [{'magFilter': 9729, 'minFilter': 9987, 'wrapS': 33071, 'wrapT': 33071}],
        'images': imgs, 'accessors': accs, 'bufferViews': views,
    }
    if animations:
        gltf['animations'] = animations
    while len(blob) % 4:
        blob.append(0)
    gltf['buffers'] = [{'byteLength': len(blob)}]
    js = json.dumps(gltf, separators=(',', ':')).encode()
    js += b' ' * ((4 - len(js) % 4) % 4)
    with open(path, 'wb') as f:
        f.write(struct.pack('<III', 0x46546C67, 2, 12 + 8 + len(js) + 8 + len(blob)))
        f.write(struct.pack('<II', len(js), 0x4E4F534A)); f.write(js)
        f.write(struct.pack('<II', len(blob), 0x004E4942)); f.write(blob)
