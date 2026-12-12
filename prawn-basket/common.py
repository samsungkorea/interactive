"""Shared helpers: read the prawn GLB (node tree + vertex positions) and basket dimensions.
All prawn-internal maths is in glTF coordinates (x along the body, y up, z toward the viewer)."""
import json, struct, os
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
PRAWN = os.path.join(HERE, "..", "kuruma-prawn", "kuruma_prawn_rig.glb")
SAMPLES = os.path.join(HERE, "..", "kuruma-prawn", "reference", "anatomy_samples.json")
BASKET = os.path.join(HERE, "..", "red-sokuri", "red_sokuri_big.glb")
K = 1.75                                            # basket scale used for red_sokuri_big
R_RIM, HEIGHT, R_BASE, WALL_T = 17.6 * K, 11.5 * K, 9.0 * K, 0.16 * K ** 0.5
CHAIN = ["Body", "Seg1", "Seg2", "Seg3", "Seg4", "Seg5", "Seg6", "Tail"]
FLEX = np.radians([8, 16, 24, 28, 30, 28, 26])     # full curl of each abdominal joint


def wall_profile(n=120):
    """Basket surface centre line as (radius, height), base edge -> rim."""
    p0, p1, p2, p3 = (np.array(q) for q in ([R_BASE, 0.0], [14.6 * K, 0.1 * K], [16.9 * K, 5.6 * K], [R_RIM, HEIGHT]))
    t = np.linspace(0, 1, n)[:, None]
    return ((1 - t) ** 3) * p0 + 3 * ((1 - t) ** 2) * t * p1 + 3 * (1 - t) * t * t * p2 + t ** 3 * p3


def read_glb(path):
    with open(path, "rb") as f:
        data = f.read()
    jl = struct.unpack_from("<I", data, 12)[0]
    js = json.loads(data[20:20 + jl])
    bo = 20 + jl + 8
    comp = {5126: ("<f4", 4), 5123: ("<u2", 2), 5125: ("<u4", 4)}
    nc = {"SCALAR": 1, "VEC2": 2, "VEC3": 3}

    def acc(i):
        a = js["accessors"][i]
        bv = js["bufferViews"][a["bufferView"]]
        dt, _ = comp[a["componentType"]]
        n = nc[a["type"]]
        off = bo + bv.get("byteOffset", 0) + a.get("byteOffset", 0)
        return np.frombuffer(data, dt, a["count"] * n, off).reshape(a["count"], n)

    nodes = {}
    for i, nd in enumerate(js["nodes"]):
        nodes[i] = dict(name=nd["name"], t=np.array(nd.get("translation", [0, 0, 0]), float),
                        children=nd.get("children", []), mesh=nd.get("mesh"), parent=None)
    for i, nd in nodes.items():
        for c in nd["children"]:
            nodes[c]["parent"] = i
    by = {nd["name"]: nd for nd in nodes.values()}
    for nd in nodes.values():
        nd["pname"] = nodes[nd["parent"]]["name"] if nd["parent"] is not None else None

    def verts(name):
        m = js["meshes"][by[name]["mesh"]]
        return np.vstack([acc(p["attributes"]["POSITION"]) for p in m["primitives"]]).astype(float)
    return by, verts


def rot(axis, ang):
    axis = np.asarray(axis, float)
    axis = axis / np.linalg.norm(axis)
    x, y, z = axis
    c, s = np.cos(ang), np.sin(ang)
    C = 1 - c
    return np.array([[c + x * x * C, x * y * C - z * s, x * z * C + y * s],
                     [y * x * C + z * s, c + y * y * C, y * z * C - x * s],
                     [z * x * C - y * s, z * y * C + x * s, c + z * z * C]])


def mat(R=None, t=None):
    M = np.eye(4)
    if R is not None:
        M[:3, :3] = R
    if t is not None:
        M[:3, 3] = t
    return M


# glTF (y up) <-> Blender (z up):  blender = (x, -z, y)
G2B = np.array([[1, 0, 0, 0], [0, 0, -1, 0], [0, 1, 0, 0], [0, 0, 0, 1.0]])
B2G = G2B.T
