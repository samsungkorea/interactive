"""Step 2: everything the live viewer needs, in scene.json.

  rig      node names, parents, offsets, and the far end ("tip") of every appendage piece
  spheres  collision spheres of a prawn: per body part, in that part's frame, so the shape follows
           the curl of the abdomen. r = radius against other prawns, rb = radius against the basket
           (rb is large enough that the spheres enclose the whole body mesh)
  bowl     inside surface of the basket as tangent lines of its profile (a convex region)
  poses    relaxed joint rotations of all appendages for 16 roll angles of a prawn lying on a
           floor: legs, swimmerets and antennae hang under gravity and rest on the floor
  prawns   where each one starts (from sim_bodies.py) and how curled it is
"""
import json, os, sys, time
import numpy as np
from scipy.spatial import cKDTree
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import *

nodes, verts = read_glb(PRAWN)
samples = {s["node"]: (np.array(s["p"]).reshape(-1, 3), np.array(s["r"])) for s in json.load(open(SAMPLES))}
bodies = json.load(open(os.path.join(HERE, "pile_bodies.json")))
D = np.pi / 180
LEAN = 12 * D
BODY_R = 0.12
ROLLS = 16
names = list(nodes)
idx = {n: i for i, n in enumerate(names)}
limb_nodes = [n for n in names if n.startswith("L_")]


def chain_mats(curl):
    M, out = np.eye(4), {}
    for j, n in enumerate(CHAIN):
        M = M @ mat(rot([0, 0, 1], -FLEX[j - 1] * curl) if j else None, nodes[n]["t"])
        out[n] = M
    return out


# ---- collision spheres -------------------------------------------------------------------
vcache = {n: verts(n) for n in CHAIN}
spheres = []          # (chain index, x, y, z, r, rb)
for ci, n in enumerate(CHAIN):
    V = vcache[n]
    lo, hi = V[:, 0].min(), V[:, 0].max()
    nb = max(1, int(round((hi - lo) / 1.15)))
    edges = np.linspace(lo, hi, nb + 1)
    for a, b in zip(edges[:-1], edges[1:]):
        Q = V[(V[:, 0] >= a) & (V[:, 0] <= b)]
        if len(Q) < 8:
            continue
        c = (Q.min(0) + Q.max(0)) / 2
        ext = Q.max(0) - Q.min(0)
        r = max(0.22, 0.5 * min(ext[1], ext[2]))
        rb = np.linalg.norm(Q - c, axis=1).max() + 0.03
        spheres.append([ci, *c, r, rb])
# the folded legs under the thorax (also gives the body a keel, so it lies on its side)
leg = []
for n in limb_nodes:
    k = n.split("_")
    if k[1] == "W" and int(k[4]) <= 4:
        P, T, nd = samples[n][0], np.zeros(3), nodes[n]
        while nd["name"] != "Body":
            T += nd["t"]
            nd = nodes[nd["pname"]]
        leg.append(P + T)
leg = np.vstack(leg)
for a, b in zip(*[np.quantile(leg[:, 0], q) for q in ([0, 1 / 3, 2 / 3], [1 / 3, 2 / 3, 1])]):
    Q = leg[(leg[:, 0] >= a) & (leg[:, 0] <= b)]
    c = Q.mean(0)
    c[2] = 0.0
    spheres.append([0, *c, 0.75, 0.75])
spheres = np.array(spheres)
# check: every body vertex is inside some basket-sphere
worst = 0.0
for ci, n in enumerate(CHAIN):
    S = spheres[spheres[:, 0] == ci]
    V = vcache[n][::7]
    d = (np.linalg.norm(V[:, None, :] - S[None, :, 1:4], axis=2) - S[None, :, 5]).min(1)
    worst = max(worst, d.max())
print(f"spheres {len(spheres)}; body vertex furthest outside the basket-spheres: {worst:.3f} cm (<= 0 means fully enclosed)")

# ---- basket inside surface as tangent lines in the (radius, height) half-plane ------------
prof = wall_profile(400)
MARG = WALL_T / 2 + 0.04
lines = [[0.0, -1.0, -MARG]]                              # floor: -y <= -MARG
for i in np.linspace(8, 399, 16).astype(int):
    tg = prof[min(i + 1, 399)] - prof[max(i - 1, 0)]
    nrm = np.array([tg[1], -tg[0]]) / np.linalg.norm(tg)   # outward (toward larger radius / down)
    lines.append([nrm[0], nrm[1], float(nrm @ prof[i]) - MARG])
lines.append([1.0, 0.0, R_RIM - MARG])
lines.append([0.0, 1.0, HEIGHT + 14.0])                    # lid well above the rim
L = np.array(lines)
chk = (prof @ L[1:17, :2].T - L[1:17, 2]).max(1)
print(f"bowl lines {len(lines)}; real surface relative to the collision surface: {chk.min():.3f} .. {chk.max():.3f} cm (positive = collision surface is inside the mesh)")

# ---- appendage tips ------------------------------------------------------------------------
children = {n: [c for c in limb_nodes if nodes[c]["pname"] == n] for n in limb_nodes}
tips = {}
for n in limb_nodes:
    P, r = samples[n]
    far = np.argmax(np.linalg.norm(P, axis=1))
    tips[n] = [*P[far], float(r[far])]


# ---- relaxed poses for a prawn lying on a floor, by roll angle ----------------------------
def dofs(name):
    k = name.split("_")
    kind, ident, side, bi = k[1], int(k[2]), int(k[3]), int(k[4])
    u = (0, side * np.sin(LEAN), np.cos(LEAN))
    X, Y, Z = (1, 0, 0), (0, 1, 0), (0, 0, 1)
    out_lo, out_hi = (-75, 30) if side > 0 else (-30, 75)
    if kind == "W":
        return {0: [(u, -40, 40, 1), (X, out_lo, out_hi, 1)], 3: [(u, -25, 25, 1)], 4: [(u, -60, 35, 1)],
                5: [(u, -40, 40, 1)], 6: [(u, -20, 20, 1)]}.get(bi, [])
    if kind == "M":
        return {0: [(Z, -20, 20, 1), (X, -25, 25, 1)], 3: [(Z, -20, 20, 1)], 4: [(Z, -20, 20, 1)], 5: [(Z, -20, 20, 1)]}.get(bi, [])
    if kind == "A" and ident == 1:
        return [(Z, -10, 10, 1), (Y, -10, 10, 1)] if bi == 0 else [(Z, -25, 25, 1), (Y, -25, 25, 1)]
    if kind == "A":
        if bi == 0:
            return [(Z, -6, 6, 1)]
        return [] if bi == 1 else [(Z, -24, 24, 2.5), (X, -24, 24, 2.5), (Y, -24, 24, 2.5)]
    if kind.startswith("P"):
        return [(Z, -45, 50, 1), (X, -35, 35, 1)] if bi == 0 else [(Z, -20, 20, 1), (X, -12, 12, 1)]
    return []


def basal(name):
    k = name.split("_")
    kind, bi = k[1], int(k[4])
    return (kind in "WM" and bi <= 2) or (kind == "A" and bi <= 1) or (kind.startswith("P") and bi == 0) or kind == "S"


DOF = {n: [(a, lo * D, hi * D, s) for a, lo, hi, s in dofs(n)] for n in limb_nodes}
limbs = {}
for n in limb_nodes:
    limbs.setdefault("_".join(n.split("_")[:4]), []).append(n)
for k in limbs:
    limbs[k].sort(key=lambda n: int(n.split("_")[4]))


def jrot(n, th):
    R = np.eye(3)
    for t, (a, *_) in zip(th, DOF[n]):
        R = R @ rot(a, t)
    return R


def quat(R):
    w = np.sqrt(max(0.0, 1 + R[0, 0] + R[1, 1] + R[2, 2])) / 2
    if w < 1e-6:
        return [1.0, 0.0, 0.0, 0.0]
    return [(R[2, 1] - R[1, 2]) / (4 * w), (R[0, 2] - R[2, 0]) / (4 * w), (R[1, 0] - R[0, 1]) / (4 * w), w]


REST_CURL = 0.15
poses = []
t0 = time.time()
for k in range(ROLLS):
    phi = 2 * np.pi * k / ROLLS
    W = mat(rot([1, 0, 0], phi))
    base = {n: W @ M for n, M in chain_mats(REST_CURL).items()}
    obst = []
    for n in CHAIN:
        V = vcache[n][::10]
        bins = np.round(V[:, 0] / 0.5).astype(int)
        cen = np.zeros_like(V)
        for q in np.unique(bins):
            cen[bins == q] = V[bins == q].mean(0)
        fill = np.vstack([V, (V[::3] + cen[::3]) / 2, cen[::6]])
        obst.append(fill @ base[n][:3, :3].T + base[n][:3, 3])
    obst = np.vstack(obst)
    tree = cKDTree(obst)
    # the floor the prawn lies on: under its lowest collision sphere
    floor = min((base[CHAIN[int(s[0])]] @ [*s[1:4], 1])[1] - s[4] for s in spheres)

    def energy(mats, limb, th):
        g = pen = wsum = 0.0
        for n in limb:
            P, r = samples[n]
            Pw = P @ mats[n][:3, :3].T + mats[n][:3, 3]
            w = r * r + 1e-4
            g += (w * Pw[:, 1]).sum()
            wsum += w.sum()
            if not basal(n):
                d, _ = tree.query(Pw, distance_upper_bound=1.0)
                pen += (np.maximum(0, r + BODY_R - d) ** 2).sum() + (np.maximum(0, floor + r - Pw[:, 1]) ** 2).sum()
        stiff = sum(s * (t / max(abs(lo), abs(hi))) ** 2 for n in limb for t, (_, lo, hi, s) in zip(th[n], DOF[n]))
        return g / wsum + 200 * pen + 0.12 * stiff

    def fk(limb, th):
        mats = {}
        for n in limb:
            p = nodes[n]["pname"]
            mats[n] = (mats[p] if p in mats else base[p]) @ mat(jrot(n, th[n]), nodes[n]["t"])
        return mats

    pose = {}
    for key, limb in limbs.items():
        th = {n: [0.0] * len(DOF[n]) for n in limb}
        E = energy(fk(limb, th), limb, th)
        for step in (16 * D, 16 * D, 6 * D, 6 * D, 2 * D, 2 * D):
            for n in limb:
                for q in range(len(DOF[n])):
                    lo, hi = DOF[n][q][1], DOF[n][q][2]
                    for sgn in (1, -1):
                        while True:
                            old = th[n][q]
                            new = float(np.clip(old + sgn * step, lo, hi))
                            if new == old:
                                break
                            th[n][q] = new
                            E2 = energy(fk(limb, th), limb, th)
                            if E2 < E - 1e-6:
                                E = E2
                            else:
                                th[n][q] = old
                                break
        for n in limb:
            pose[n] = quat(jrot(n, th[n]))
    poses.append([round(float(v), 4) for n in limb_nodes for v in pose[n]])
    print(f"roll {k * 360 // ROLLS:3d} deg relaxed ({time.time() - t0:.0f}s)", flush=True)

# start with the pile centred in the basket: shift every prawn by the pile's horizontal centroid
# (the viewer settles the pile on its collision spheres before the first frame)
_c = np.mean([np.array(b["world"])[:3, 3] for b in bodies], axis=0)
for b in bodies:
    W = np.array(b["world"])
    W[0, 3] -= _c[0]
    W[2, 3] -= _c[2]
    b["world"] = W.tolist()
print("pile centroid moved by", np.round(_c[[0, 2]], 2), "cm to the centre")
out = dict(nodes=names, parent=[idx.get(nodes[n]["pname"], -1) for n in names],
           t=[round(float(v), 4) for n in names for v in nodes[n]["t"]],
           limb=[idx[n] for n in limb_nodes], tips=[round(float(v), 4) for n in limb_nodes for v in tips[n]],
           spheres=[[int(s[0])] + [round(float(v), 4) for v in s[1:]] for s in spheres],
           bowl=[[round(float(v), 5) for v in l] for l in lines], restCurl=REST_CURL, rolls=ROLLS, poses=poses,
           prawns=[dict(w=[round(float(v), 4) for v in np.array(b["world"])[:3].ravel()], curl=round(b["curl"], 4)) for b in bodies])
json.dump(out, open(os.path.join(HERE, "scene.json"), "w"), separators=(",", ":"))
print("wrote scene.json", os.path.getsize(os.path.join(HERE, "scene.json")))
