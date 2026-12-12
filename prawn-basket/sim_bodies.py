"""Step 1: drop the prawn bodies into the big basket with Blender's rigid-body solver.
Each prawn is a rigid compound (carapace, abdominal segments with a random curl, tail fan and
a block for the folded legs under the thorax). Writes pile_bodies.json: curl + resting pose."""
import bpy, json, math, os, sys
import numpy as np
from mathutils import Matrix
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import *

N = int(os.environ.get("PRAWNS", "28"))
rng = np.random.default_rng(int(os.environ.get("SEED", "7")))
nodes, verts = read_glb(PRAWN)
samples = json.load(open(SAMPLES))
bpy.ops.wm.read_factory_settings(use_empty=True)
sc = bpy.context.scene
bpy.ops.rigidbody.world_add()
sc.rigidbody_world.substeps_per_frame = 20
sc.rigidbody_world.solver_iterations = 40
sc.gravity = (0, 0, -300)
sc.render.fps = 60
FRAMES = 720
sc.frame_end = FRAMES
sc.rigidbody_world.point_cache.frame_end = FRAMES


def add_rb(ob, kind, shape, mass=1.0):
    with bpy.context.temp_override(active_object=ob, object=ob, selected_objects=[ob]):
        bpy.ops.rigidbody.object_add(type=kind)
    rb = ob.rigid_body
    rb.collision_shape = shape
    rb.friction = 0.7
    rb.restitution = 0.0
    rb.mass = mass
    rb.linear_damping = 0.25
    rb.angular_damping = 0.5
    rb.use_margin = True
    rb.collision_margin = 0.06
    return rb


def mesh_ob(name, pts, faces=()):
    me = bpy.data.meshes.new(name)
    me.from_pydata([tuple(p) for p in pts], [], [tuple(f) for f in faces])
    ob = bpy.data.objects.new(name, me)
    sc.collection.objects.link(ob)
    return ob


# basket collider: thick solid of revolution (inside surface + 1.5 cm behind it)
prof = np.vstack([[[0.0, WALL_T / 2], [R_BASE * 0.5, WALL_T / 2]], wall_profile(40) + [[-WALL_T / 2, WALL_T / 2]]])
prof[-1, 1] += 3.0                         # a little extra height so nothing hops out
outer = prof[::-1] + [[1.5, -1.5]]
outer[-1, 0] = 0.0
sect = np.vstack([prof, outer])
SEG = 72
V, F = [], []
for k in range(SEG):
    a = 2 * math.pi * k / SEG
    V += [(r * math.cos(a), r * math.sin(a), z) for r, z in sect]
m = len(sect)
for k in range(SEG):
    for j in range(m - 1):
        a, b = k * m + j, ((k + 1) % SEG) * m + j
        F.append((a, b, b + 1, a + 1))
bk = mesh_ob("basket", V, F)
add_rb(bk, "PASSIVE", "MESH")

# leg block: basal joints of the walking legs at rest, in the Body node's frame
legpts = []
for s in samples:
    k = s["node"].split("_")
    if k[1] == "W" and int(k[4]) <= 3:
        P = np.array(s["p"]).reshape(-1, 3)
        nd, T = nodes[s["node"]], np.zeros(3)
        while nd["name"] != "Body":
            T += nd["t"]
            nd = nodes[nd["pname"]]
        legpts.append(P + T)
legpts = np.vstack(legpts)[::6]

prawns = []
for i in range(N):
    curl = float(np.clip(rng.gamma(2.0, 0.09), 0, 0.75))
    Kg, M = {}, np.eye(4)
    for j, n in enumerate(CHAIN):
        M = M @ mat(rot([0, 0, 1], -FLEX[j - 1] * curl) if j else None, nodes[n]["t"])
        Kg[n] = M
    root = mesh_ob(f"prawn{i}", [(0, 0, 0), (0.01, 0, 0), (0, 0.01, 0)], [(0, 1, 2)])
    parts = []
    for n in CHAIN:
        P = verts(n)[::25]
        Pg = P @ Kg[n][:3, :3].T + Kg[n][:3, 3]
        parts.append((n, Pg))
    parts.append(("legs", legpts @ Kg["Body"][:3, :3].T + Kg["Body"][:3, 3]))
    com = np.vstack([p for _, p in parts[:-1]]).mean(0)
    for n, Pg in parts:
        Pb = (Pg - com) @ G2B[:3, :3].T
        ch = mesh_ob(f"p{i}_{n}", Pb)
        ch.parent = root
        add_rb(ch, "ACTIVE", "CONVEX_HULL")
    add_rb(root, "ACTIVE", "COMPOUND", mass=1.0)
    layer, slot = divmod(i, 2)
    yaw = layer * 0.9 + rng.uniform(-0.3, 0.3)
    off = (slot * 2 - 1) * 4.2
    pos = (-math.sin(yaw) * off + rng.uniform(-3, 3), math.cos(yaw) * off + rng.uniform(-3, 3), 7 + layer * 5.5)
    roll = rng.choice([-1, 1]) * math.radians(90) + rng.uniform(-0.5, 0.5)
    flip = math.pi if rng.random() < 0.5 else 0.0
    root.matrix_world = Matrix.Translation(pos) @ Matrix.Rotation(yaw + flip, 4, "Z") @ Matrix.Rotation(roll, 4, "X")
    prawns.append(dict(ob=root, curl=curl, com=com.tolist()))

prev = None
for f in range(1, FRAMES + 1):
    sc.frame_set(f)
    if f in (FRAMES - 30, FRAMES):
        cur = np.array([np.array(p["ob"].matrix_world.translation) for p in prawns])
        if prev is not None:
            print("max drift over last 30 frames (cm):", round(float(np.abs(cur - prev).max()), 4))
        prev = cur
out = []
for p in prawns:
    Mb = np.array(p["ob"].matrix_world)
    # root frame = prawn frame shifted by -com, expressed in Blender axes
    Wg = B2G @ Mb @ G2B @ mat(t=-np.array(p["com"]))
    out.append(dict(curl=p["curl"], world=Wg.tolist()))
    pos = Wg[:3, 3] + Wg[:3, :3] @ np.array(p["com"])
    p["pos"] = pos
P = np.array([p["pos"] for p in prawns])
print("height range", P[:, 1].min().round(2), P[:, 1].max().round(2), "max radius", np.hypot(P[:, 0], P[:, 2]).max().round(2))
print("outside basket:", int(((np.hypot(P[:, 0], P[:, 2]) > R_RIM) | (P[:, 1] < 0)).sum()))
json.dump(out, open(os.path.join(HERE, "pile_bodies.json"), "w"))
