"""Step 2: let every appendage hang under gravity.

For each resting prawn the joints of its legs, swimmerets, antennae are relaxed one by one
(coordinate descent): an appendage sinks as low as its joint limits and a weak joint
stiffness allow, and stops where it would enter the basket or a prawn body.
Writes pile.json: world transform of every node of every prawn (glTF coordinates)."""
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
names = list(nodes)

# ---- joint freedoms -------------------------------------------------------------------
def dofs(name):
    k = name.split("_")
    kind, ident, side, bi = k[1], int(k[2]), int(k[3]), int(k[4])
    u = (0, side * np.sin(LEAN), np.cos(LEAN))
    X, Y, Z = (1, 0, 0), (0, 1, 0), (0, 0, 1)
    out_lo, out_hi = (-75, 30) if side > 0 else (-30, 75)       # swinging away from / toward the belly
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


limb_nodes = [n for n in names if n.startswith("L_")]
limbs = {}
for n in limb_nodes:
    limbs.setdefault("_".join(n.split("_")[:4]), []).append(n)
for k in limbs:
    limbs[k].sort(key=lambda n: int(n.split("_")[4]))       # parents always have a lower index

# ---- basket ------------------------------------------------------------------------------
prof = wall_profile(400)
ptree = cKDTree(prof)


def basket_pen(P, r):
    rho, y = np.hypot(P[:, 0], P[:, 2]), P[:, 1]
    floor = r + WALL_T / 2 - y
    d, _ = ptree.query(np.stack([rho, y], 1))
    yw = np.interp(rho, prof[:, 0], prof[:, 1], left=0.0, right=1e9)
    wall = np.where(y > yw, r + WALL_T / 2 - d, r + WALL_T / 2 + d)
    return np.maximum(0, np.where(rho < R_BASE, floor, np.maximum(wall, np.where(rho < prof[5, 0], floor, -1))))


# ---- body obstacles of all prawns --------------------------------------------------------
def body_mats(b):
    W, M, out = np.array(b["world"]), np.eye(4), {}
    for j, n in enumerate(CHAIN):
        M = M @ mat(rot([0, 0, 1], -FLEX[j - 1] * b["curl"]) if j else None, nodes[n]["t"])
        out[n] = W @ M
    return out


vcache = {n: verts(n) for n in CHAIN}
obst = []
for b in bodies:
    BM = body_mats(b)
    b["mats"] = BM
    for n in CHAIN:
        V = vcache[n][::10]
        bins = np.round(V[:, 0] / 0.5).astype(int)
        cen = np.zeros_like(V)
        for q in np.unique(bins):
            cen[bins == q] = V[bins == q].mean(0)
        fill = np.vstack([V, (V[::3] + cen[::3]) / 2, cen[::6]])
        obst.append(fill @ BM[n][:3, :3].T + BM[n][:3, 3])
obst = np.vstack(obst)
otree = cKDTree(obst)
print("obstacle points", len(obst))


def energy(mats, limb, th):
    g = pen = wsum = 0.0
    for n in limb:
        P, r = samples[n]
        Pw = P @ mats[n][:3, :3].T + mats[n][:3, 3]
        w = r * r + 1e-4
        g += (w * Pw[:, 1]).sum()
        wsum += w.sum()
        if not basal(n):
            d, _ = otree.query(Pw, distance_upper_bound=1.0)
            pb = np.maximum(0, r + BODY_R - d)
            pk = basket_pen(Pw, r)
            pen += (pb ** 2).sum() + (pk ** 2).sum()
    stiff = sum(s * (t / max(abs(lo), abs(hi))) ** 2 for n in limb for t, (_, lo, hi, s) in zip(th[n], DOF[n]))
    return g / wsum + 200 * pen + 0.12 * stiff, pen


DOF = {n: [(a, lo * D, hi * D, s) for a, lo, hi, s in dofs(n)] for n in limb_nodes}


def fk(limb, th, base):
    mats = {}
    for n in limb:
        R = np.eye(3)
        for t, (a, *_ ) in zip(th[n], DOF[n]):
            R = R @ rot(a, t)
        p = nodes[n]["pname"]
        mats[n] = (mats[p] if p in mats else base[p]) @ mat(R, nodes[n]["t"])
    return mats


t0 = time.time()
result, stats, poses = [], [], []
for bi, b in enumerate(bodies):
    world = dict(b["mats"])
    quats = {}
    drop, left = [], 0.0
    for key, limb in limbs.items():
        th = {n: [0.0] * len(DOF[n]) for n in limb}
        mats = fk(limb, th, b["mats"])
        E0, _ = E, _ = energy(mats, limb, th)
        h0 = E0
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
                            m2 = fk(limb, th, b["mats"])
                            E2, _ = energy(m2, limb, th)
                            if E2 < E - 1e-6:
                                E, mats = E2, m2
                            else:
                                th[n][q] = old
                                break
        _, pen = energy(mats, limb, th)
        left = max(left, pen)
        drop.append(E0 - E)
        world.update(mats)
        for n in limb:
            R = np.eye(3)
            for t, (a, *_) in zip(th[n], DOF[n]):
                R = R @ rot(a, t)
            quats[n] = R
    result.append(world)
    poses.append(quats)
    stats.append((np.mean(drop), left))
    print(f"prawn {bi:2d}  mean energy drop {np.mean(drop):.3f}  worst residual overlap^2 {left:.4f}  ({time.time() - t0:.0f}s)", flush=True)



def quat(R):
    w = np.sqrt(max(0.0, 1 + R[0, 0] + R[1, 1] + R[2, 2])) / 2
    if w < 1e-6:
        return [1.0, 0.0, 0.0, 0.0]
    return [(R[2, 1] - R[1, 2]) / (4 * w), (R[0, 2] - R[2, 0]) / (4 * w), (R[1, 0] - R[0, 1]) / (4 * w), w]


# pile.json: the rig (names, parents, offsets) once, then per prawn its resting place, curl and
# the relaxed rotation of every joint that moved; the viewer rebuilds the pose and animates it
idx = {n: i for i, n in enumerate(names)}
out = dict(nodes=names, parent=[idx.get(nodes[n]["pname"], -1) for n in names],
           t=[round(float(v), 4) for n in names for v in nodes[n]["t"]], prawns=[])
for b, q in zip(bodies, poses):
    rq = {str(idx[n]): [round(float(v), 4) for v in quat(R)] for n, R in q.items() if not np.allclose(R, np.eye(3), atol=1e-4)}
    out["prawns"].append(dict(w=[round(float(v), 4) for v in np.array(b["world"])[:3].ravel()], curl=round(b["curl"], 4), q=rq))
json.dump(out, open(os.path.join(HERE, "pile.json"), "w"), separators=(",", ":"))
print("wrote pile.json", os.path.getsize(os.path.join(HERE, "pile.json")))
