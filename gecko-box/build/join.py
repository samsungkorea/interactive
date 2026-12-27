"""Puts the finished models into one GLB without re-encoding any of them. usage: join.py <repo root> <towel.glb> <out.glb>"""
import json, math, os, struct, sys
import numpy as np
root, towel, out = sys.argv[1:4]; P = json.load(open(os.path.dirname(os.path.abspath(__file__)) + '/place.json')); P['towel'] = dict(file=os.path.abspath(towel), at=[0, 0], y=0, turn=0)
G = dict(asset=dict(version='2.0'), scene=0, scenes=[dict(nodes=[])]); KEYS = 'nodes meshes materials textures images samplers accessors bufferViews animations'.split(); [G.setdefault(k, []) for k in KEYS]; blob = b''; used = set(); box = {}
def shift(o, d): 
    for k, v in (o.items() if isinstance(o, dict) else []):
        if isinstance(v, dict):
            if 'index' in v and k.endswith('Texture'): v['index'] += d
            shift(v, d)
for name, p in P.items():
    b = open(os.path.join(root, p['file']), 'rb').read(); n = struct.unpack('<I', b[12:16])[0]; g = json.loads(b[20:20 + n]); data = b[28 + n:]; data += b'\0' * (-len(data) % 4); D = {k: len(G[k]) for k in KEYS}; used |= set(g.get('extensionsUsed', []))
    for v in g.get('bufferViews', []): v['byteOffset'] = v.get('byteOffset', 0) + len(blob); v['buffer'] = 0
    for a in g.get('accessors', []): a['bufferView'] += D['bufferViews']
    for i in g.get('images', []): i['bufferView'] += D['bufferViews']
    for t in g.get('textures', []): t['source'] += D['images']; 'sampler' in t and t.update(sampler=t['sampler'] + D['samplers'])
    for m in g.get('materials', []): shift(m, D['textures'])
    for m in g.get('meshes', []):
        for q in m['primitives']: q['attributes'] = {k: v + D['accessors'] for k, v in q['attributes'].items()}; 'indices' in q and q.update(indices=q['indices'] + D['accessors']); 'material' in q and q.update(material=q['material'] + D['materials'])
    for o in g['nodes']: 'mesh' in o and o.update(mesh=o['mesh'] + D['meshes']); 'children' in o and o.update(children=[c + D['nodes'] for c in o['children']]); o['name'] = name + '_' + o.get('name', '')
    for a in g.get('animations', []):
        for s in a['samplers']: s['input'] += D['accessors']; s['output'] += D['accessors']
        for c in a['channels']: c['target']['node'] += D['nodes']
    for k in KEYS: G[k] += g.get(k, [])
    t = math.radians(p['turn']); G['nodes'].append(dict(name=name, translation=[p['at'][0] / 100, p['y'] / 100, p['at'][1] / 100], rotation=[0, math.sin(t / 2), 0, math.cos(t / 2)], children=[c + D['nodes'] for c in g['scenes'][g.get('scene', 0)]['nodes']])); G['scenes'][0]['nodes'].append(len(G['nodes']) - 1); blob += data
    lo, hi = np.full(3, 9.), np.full(3, -9.)
    for o in g['nodes']:
        if 'mesh' not in o or 'foot' not in p: continue
        for q in G['meshes'][o['mesh']]['primitives']:
            a = G['accessors'][q['attributes']['POSITION']]; v = G['bufferViews'][a['bufferView']]; X = np.frombuffer(blob, '<f4', a['count'] * 3, v['byteOffset'] + a.get('byteOffset', 0)).reshape(-1, 3); X = np.c_[X[:, 0] * math.cos(t) + X[:, 2] * math.sin(t), X[:, 1], -X[:, 0] * math.sin(t) + X[:, 2] * math.cos(t)] + G['nodes'][-1]['translation']; lo, hi = np.minimum(lo, X.min(0)), np.maximum(hi, X.max(0))
    if 'foot' in p: box[name] = (lo * 100, hi * 100); print(name, 'x', np.round([lo[0] * 100, hi[0] * 100], 1), 'z', np.round([lo[2] * 100, hi[2] * 100], 1), 'top', round(hi[1] * 100, 1)); assert lo[0] > -.195 and hi[0] < .195 and lo[2] > -.145 and hi[2] < .145 and hi[1] < .195, name + ' touches the box'
names = list(box)
for i, a in enumerate(names):
    for b in names[i + 1:]: gap = max(max(box[a][0][k] - box[b][1][k], box[b][0][k] - box[a][1][k]) for k in (0, 2)); print(a, b, 'gap', round(gap, 1), 'cm'); assert gap > 0
G = {k: v for k, v in G.items() if v or k == 'scene'}; G['buffers'] = [dict(byteLength=len(blob))]; used and G.update(extensionsUsed=sorted(used)); j = json.dumps(G, separators=(',', ':'), ensure_ascii=False).encode(); j += b' ' * (-len(j) % 4)
open(out, 'wb').write(struct.pack('<4sII', b'glTF', 2, 28 + len(j) + len(blob)) + struct.pack('<I4s', len(j), b'JSON') + j + struct.pack('<I4s', len(blob), b'BIN\0') + blob); print(out, os.path.getsize(out) // 1024, 'KB', sum(G['accessors'][q['indices']]['count'] for m in G['meshes'] for q in m['primitives']) // 3, 'tris')
