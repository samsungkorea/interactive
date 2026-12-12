"""Red plastic colander basket (소쿠리), modelled from product photos.

Real square holes: every surface patch is a lattice of ribs with the cells between
them left open, then given wall thickness. Units: cm. Output: red_sokuri.glb / .blend
"""
import bpy, bmesh, math, os
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
bpy.ops.wm.read_factory_settings(use_empty=True)

# SOKURI_SCALE makes a bigger basket of the same shape; the holes stay about the same size.
K = float(os.environ.get("SOKURI_SCALE", "1"))
NAME = "red_sokuri" if K == 1 else "red_sokuri_big"
R_RIM, HEIGHT, R_BASE = 17.6 * K, 11.5 * K, 9.0 * K     # inner rim radius, height, flat base radius
T = 0.16 * K ** 0.5                         # wall thickness
RIB = 0.12 * K ** 0.3                       # rib width
NCOL = 36 * int(round(6 * K ** 0.75))       # vertical ribs round the wall
PITCH = 2 * math.pi * R_RIM / NCOL * 0.86   # spacing of the horizontal ribs
LIP = K ** 0.6                              # rim lip size factor


def bezier(p0, p1, p2, p3, n):
    t = np.linspace(0, 1, n)[:, None]
    P = ((1 - t) ** 3) * p0 + 3 * ((1 - t) ** 2) * t * p1 + 3 * (1 - t) * t * t * p2 + t ** 3 * p3
    return P


def resample(P, step):
    s = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))])
    n = max(2, int(round(s[-1] / step)))
    u = np.linspace(0, s[-1], n + 1)
    return np.stack([np.interp(u, s, P[:, 0]), np.interp(u, s, P[:, 1])], 1), s[-1]


def lattice(bm, prof, ncol, solid_rows=(), rib=RIB, major=0, phase=0.0):
    """prof: (n+1, 2) points (r, z), one per horizontal rib centre line. Cells between
    consecutive lines are open unless the row index is in solid_rows."""
    n = len(prof) - 1
    # rib edge lines: for every centre line two lines (below/above) offset along the profile
    lines = []
    for i in range(n + 1):
        a = prof[max(i - 1, 0)]
        b = prof[min(i + 1, n)]
        d = (b - a) / (np.linalg.norm(b - a) + 1e-9)
        lo = prof[i] - d * rib / 2 if i > 0 else prof[i]
        hi = prof[i] + d * rib / 2 if i < n else prof[i]
        lines += [lo, hi]
    V = []
    for (r, z) in lines:
        row = []
        for c in range(ncol):
            w = rib * (1.9 if major and c % major == 0 else 1.0)
            half = min((w / 2) / max(r, 1e-6), math.pi / ncol * 0.8)
            a0 = 2 * math.pi * c / ncol + phase
            for a in (a0 - half, a0 + half):
                row.append(bm.verts.new((r * math.cos(a), r * math.sin(a), z)))
        V.append(row)
    m = 2 * ncol
    for j in range(len(lines) - 1):
        ring_is_rib = j % 2 == 0                  # between lo and hi of one centre line
        row = j // 2
        for k in range(m):
            col_is_rib = k % 2 == 0
            if not ring_is_rib and not col_is_rib and row not in solid_rows:
                continue                          # the hole
            a, b = V[j][k], V[j][(k + 1) % m]
            c, d = V[j + 1][(k + 1) % m], V[j + 1][k]
            if (a.co - d.co).length < 1e-7:
                continue
            bm.faces.new((a, b, c, d))


def revolve(bm, prof, seg=NCOL):
    """Solid of revolution surface (no holes) from an open profile."""
    V = [[bm.verts.new((r * math.cos(2 * math.pi * c / seg), r * math.sin(2 * math.pi * c / seg), z))
          for c in range(seg)] for r, z in prof]
    for j in range(len(prof) - 1):
        for k in range(seg):
            bm.faces.new((V[j][k], V[j][(k + 1) % seg], V[j + 1][(k + 1) % seg], V[j + 1][k]))
    return V


def closed_ring(bm, sect, seg=NCOL):
    """Closed cross-section (list of (r, z), counter-clockwise) swept round the axis."""
    V = revolve(bm, list(sect) + [sect[0]], seg)


bm = bmesh.new()

# --- wall: from the base edge up to just under the rim -------------------------------
wall_curve = bezier(np.array([R_BASE, 0.0]), np.array([14.6 * K, 0.1 * K]), np.array([16.9 * K, 5.6 * K]),
                    np.array([R_RIM, HEIGHT]), 200)
wall, wall_len = resample(wall_curve, PITCH)
nw = len(wall) - 1
mid = int(round(nw * 0.52))
# closed bands as on the photos: at the foot of the wall, one round the middle, a wide one under the rim
lattice(bm, wall, NCOL, solid_rows={0, mid, nw - 2, nw - 1}, major=9)

# --- base: fewer ribs toward the centre, separated by closed rings --------------------
def flat(r0, r1, step=PITCH):
    n = max(2, int(round((r0 - r1) / step)))
    return np.stack([np.linspace(r1, r0, n + 1), np.zeros(n + 1)], 1)

b1 = flat(R_BASE, 4.6 * K)
lattice(bm, b1, NCOL // 2, solid_rows={0}, major=9)
b2 = flat(4.6 * K, 2.3 * K)
lattice(bm, b2, NCOL // 4, solid_rows={0}, major=9)
revolve(bm, [(0.0001, 0.0), (0.8 * K, 0.0), (1.6 * K, 0.0), (2.3 * K, 0.0)])

bm.normal_update()
me = bpy.data.meshes.new("shell")
bm.to_mesh(me)
bm.free()
shell = bpy.data.objects.new("shell", me)
bpy.context.scene.collection.objects.link(shell)
bpy.context.view_layer.objects.active = shell
shell.select_set(True)
bpy.ops.object.mode_set(mode="EDIT")
bpy.ops.mesh.select_all(action="SELECT")
bpy.ops.mesh.remove_doubles(threshold=1e-4)
bpy.ops.mesh.normals_make_consistent(inside=False)
bpy.ops.object.mode_set(mode="OBJECT")
sol = shell.modifiers.new("t", "SOLIDIFY")
sol.thickness = T
sol.offset = 0.0
sol.use_even_offset = True
bpy.ops.object.modifier_apply(modifier="t")

# --- solid parts: rolled rim, raised outer ribs, foot ring ------------------------------
bm = bmesh.new()
# rim: the wall top turns outward into a rounded lip that hangs down a little
cx, cz, ro, ri = R_RIM + 0.62 * LIP, HEIGHT - 0.05, 0.78 * LIP, 0.78 * LIP - 0.2 * LIP
outer = [(cx + ro * math.cos(a), cz + ro * math.sin(a)) for a in np.linspace(math.radians(200), math.radians(-28), 22)]
inner = [(cx + ri * math.cos(a), cz + ri * math.sin(a)) for a in np.linspace(math.radians(-28), math.radians(180), 18)]
sect = [(R_RIM - T / 2, HEIGHT - 0.55 * LIP)] + outer + inner + [(R_RIM + T / 2, HEIGHT - 0.55 * LIP)]
closed_ring(bm, sect[::-1])

# raised ribs on the outside of the wall, in line with the wider lattice ribs
tang = np.gradient(wall, axis=0)
tang /= np.linalg.norm(tang, axis=1)[:, None]
nrm = np.stack([tang[:, 1], -tang[:, 0]], 1)          # outward
for c in range(0, NCOL, 9):
    a0 = 2 * math.pi * c / NCOL
    rows = []
    for (r, z), nv in zip(wall, nrm):
        base = np.array([r, z]) + nv * (T / 2 - 0.01)
        top = np.array([r, z]) + nv * (T / 2 + 0.12)
        h = 0.11 / r
        rows.append([bm.verts.new((p[0] * math.cos(a), p[0] * math.sin(a), p[1]))
                     for p, a in ((base, a0 - h), (top, a0 - h * 0.7), (top, a0 + h * 0.7), (base, a0 + h))])
    for j in range(len(rows) - 1):
        for k in range(3):
            bm.faces.new((rows[j][k], rows[j][k + 1], rows[j + 1][k + 1], rows[j + 1][k]))
    bm.faces.new(rows[0][::-1])
    bm.faces.new(rows[-1])

# foot ring under the edge of the base
closed_ring(bm, [(R_BASE - 0.12, -T / 2 + 0.01), (R_BASE + 0.12, -T / 2 + 0.01), (R_BASE + 0.08, -0.42), (R_BASE - 0.08, -0.42)])
# small nub left by the injection gate, under the centre
revolve(bm, [(0.0001, -0.2), (0.22, -0.2), (0.3, -T / 2 + 0.01)], seg=24)

bm.normal_update()
me2 = bpy.data.meshes.new("solid")
bm.to_mesh(me2)
bm.free()
solid = bpy.data.objects.new("solid", me2)
bpy.context.scene.collection.objects.link(solid)
bpy.ops.object.select_all(action="DESELECT")
solid.select_set(True)
bpy.context.view_layer.objects.active = solid
bpy.ops.object.mode_set(mode="EDIT")
bpy.ops.mesh.select_all(action="SELECT")
bpy.ops.mesh.normals_make_consistent(inside=False)
bpy.ops.object.mode_set(mode="OBJECT")
shell.select_set(True)
bpy.context.view_layer.objects.active = shell
bpy.ops.object.join()
ob = bpy.context.view_layer.objects.active
ob.name = "Sokuri"
ob.data.name = "Sokuri"

mat = bpy.data.materials.new("red plastic")
mat.use_nodes = True
b = mat.node_tree.nodes["Principled BSDF"]
b.inputs["Base Color"].default_value = (0.62, 0.008, 0.008, 1)
b.inputs["Roughness"].default_value = 0.32
b.inputs["Metallic"].default_value = 0.0
ob.data.materials.append(mat)
bpy.ops.object.shade_smooth()
ob.data.set_sharp_from_angle(angle=math.radians(40))

print("faces", len(ob.data.polygons), "verts", len(ob.data.vertices), "wall rows", nw)
bpy.ops.wm.save_as_mainfile(filepath=os.path.join(HERE, NAME + ".blend"))
bpy.ops.export_scene.gltf(filepath=os.path.join(HERE, NAME + ".glb"), export_format="GLB", export_yup=True,
                          export_animations=False)
print("wrote", os.path.getsize(os.path.join(HERE, NAME + ".glb")))
