"""
보리새우(Marsupenaeus japonicus) 절차적 모델 — Blender 5.x

사용법:
  blender -b -P build_prawn.py -- [--render] [--quick] [--view side|three|top|all]
  또는  python3 build_prawn.py --render   (pip install bpy 환경)

단위: 1 Blender unit = 1 cm. 머리가 -X, 꼬리가 +X, 등이 +Z.
"""
import bpy
import bmesh
import math
import os
import sys
import numpy as np
from mathutils import Vector, Matrix

HERE = os.path.dirname(os.path.abspath(__file__))
rng = np.random.default_rng(7)

argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else sys.argv[1:]
DO_RENDER = "--render" in argv
QUICK = "--quick" in argv
VIEW = "all"
if "--view" in argv:
    VIEW = argv[argv.index("--view") + 1]


# ---------------------------------------------------------------------------
# 기본 유틸
# ---------------------------------------------------------------------------
def reset_scene():
    bpy.ops.wm.read_factory_settings(use_empty=True)


def smoothstep(e0, e1, x):
    t = np.clip((x - e0) / (e1 - e0), 0.0, 1.0)
    return t * t * (3 - 2 * t)


def catmull(ctrl, n):
    """Catmull-Rom 스플라인으로 제어점을 n개 점으로 보간."""
    P = np.asarray(ctrl, dtype=float)
    P = np.vstack([2 * P[0] - P[1], P, 2 * P[-1] - P[-2]])
    segs = len(P) - 3
    out = []
    for i in range(n):
        s = i / (n - 1) * segs
        k = min(int(s), segs - 1)
        t = s - k
        p0, p1, p2, p3 = P[k], P[k + 1], P[k + 2], P[k + 3]
        t2, t3 = t * t, t * t * t
        out.append(0.5 * ((2 * p1) + (-p0 + p2) * t + (2 * p0 - 5 * p1 + 4 * p2 - p3) * t2
                          + (-p0 + 3 * p1 - 3 * p2 + p3) * t3))
    return np.array(out)


def arclen(pts):
    d = np.linalg.norm(np.diff(pts, axis=0), axis=1)
    return np.concatenate([[0], np.cumsum(d)])


def frames(pts, up_hint):
    """평행 이동 프레임: 접선 T, 위 N, 옆 B."""
    T = np.gradient(pts, axis=0)
    T /= np.linalg.norm(T, axis=1, keepdims=True)
    up = np.asarray(up_hint, float)
    N = np.zeros_like(T)
    B = np.zeros_like(T)
    n = up - T[0] * np.dot(up, T[0])
    if np.linalg.norm(n) < 1e-6:
        n = np.array([0, 1.0, 0]) - T[0] * T[0][1]
    n /= np.linalg.norm(n)
    for i in range(len(T)):
        if i > 0:
            n = n - T[i] * np.dot(n, T[i])
            n /= np.linalg.norm(n)
        N[i] = n
        B[i] = np.cross(T[i], n)
    return T, N, B


def build_mesh(name, verts, faces, uvs=None, smooth=True, mat=None, parent=None):
    me = bpy.data.meshes.new(name)
    me.from_pydata([tuple(v) for v in verts], [], [tuple(f) for f in faces])
    me.update()
    if uvs is not None:
        uvl = me.uv_layers.new(name="UVMap")
        flat = []
        for poly in me.polygons:
            for li in poly.loop_indices:
                flat.append(uvs[(poly.index, li - poly.loop_start)])
        uvl.data.foreach_set("uv", np.array(flat, dtype=np.float32).ravel())
    if smooth:
        me.polygons.foreach_set("use_smooth", [True] * len(me.polygons))
    ob = bpy.data.objects.new(name, me)
    bpy.context.collection.objects.link(ob)
    if mat:
        me.materials.append(mat)
    if parent:
        ob.parent = parent
    return ob


def tube(name, pts, section, up_hint=(0, 0, 1), ring=24, u_range=(0, 1),
         cap_start=True, cap_end=True, mat=None, parent=None, frames_override=None, phase=0.0):
    """
    pts     : (n,3) 중심선
    section : f(i, s, phi) -> (side, up)  (s: 0~1 길이 비율)
    UV      : u = 길이방향, v = 둘레방향
    """
    pts = np.asarray(pts, float)
    n = len(pts)
    T, N, B = frames_override if frames_override is not None else frames(pts, up_hint)
    L = arclen(pts)
    S = L / L[-1] if L[-1] > 0 else np.linspace(0, 1, n)
    verts = []
    for i in range(n):
        for k in range(ring):
            phi = 2 * math.pi * k / ring + phase
            sd, upv = section(i, S[i], phi)
            verts.append(pts[i] + B[i] * sd + N[i] * upv)
    faces, uvs = [], {}
    fi = 0
    for i in range(n - 1):
        for k in range(ring):
            k2 = (k + 1) % ring
            a, b_, c, d = i * ring + k, i * ring + k2, (i + 1) * ring + k2, (i + 1) * ring + k
            faces.append((a, b_, c, d))
            u0 = u_range[0] + (u_range[1] - u_range[0]) * S[i]
            u1 = u_range[0] + (u_range[1] - u_range[0]) * S[i + 1]
            v0, v1 = k / ring, (k + 1) / ring
            for j, uv in enumerate([(u0, v0), (u0, v1), (u1, v1), (u1, v0)]):
                uvs[(fi, j)] = uv
            fi += 1
    for which, flag in ((0, cap_start), (n - 1, cap_end)):
        if not flag:
            continue
        c_idx = len(verts)
        verts.append(pts[which] + (T[which] * (-0.0 if which == 0 else 0.0)))
        u = u_range[0] if which == 0 else u_range[1]
        for k in range(ring):
            k2 = (k + 1) % ring
            a, b_ = which * ring + k, which * ring + k2
            faces.append((a, b_, c_idx) if which == n - 1 else (b_, a, c_idx))
            for j in range(3):
                uvs[(fi, j)] = (u, 0.25)
            fi += 1
    return build_mesh(name, verts, faces, uvs, mat=mat, parent=parent)


def flat_blade(name, outline_fn, length_pts, up_hint, thickness, ring=20, **kw):
    """납작한 판(꼬리부채, 더듬이비늘, 이마뿔 등)을 tube 로 만든다."""
    def sec(i, s, phi):
        w = outline_fn(s)
        return (math.cos(phi) * thickness * (0.3 + 0.7 * min(1, w * 4)),
                math.sin(phi) * w)
    return tube(name, length_pts, sec, up_hint=up_hint, ring=ring, **kw)


# ---------------------------------------------------------------------------
# 재질
# ---------------------------------------------------------------------------
def principled(mat):
    mat.use_nodes = True
    nt = mat.node_tree
    for nd in list(nt.nodes):
        nt.nodes.remove(nd)
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    nt.links.new(bsdf.outputs[0], out.inputs[0])
    return nt, bsdf


def set_in(bsdf, name, val):
    if name in bsdf.inputs:
        bsdf.inputs[name].default_value = val


def shell_defaults(bsdf, sss=0.2, rough=0.38, coat=0.45):
    set_in(bsdf, "Roughness", rough)
    set_in(bsdf, "Subsurface Weight", sss)
    set_in(bsdf, "Subsurface Radius", (0.8, 0.6, 0.45))
    set_in(bsdf, "Subsurface Scale", 0.25)
    set_in(bsdf, "Coat Weight", coat)
    set_in(bsdf, "Coat Roughness", 0.14)
    set_in(bsdf, "Specular IOR Level", 0.5)


def add_bump(nt, bsdf, scale=60.0, strength=0.06):
    tex = nt.nodes.new("ShaderNodeTexNoise")
    tex.inputs["Scale"].default_value = scale
    tex.inputs["Detail"].default_value = 6
    bump = nt.nodes.new("ShaderNodeBump")
    bump.inputs["Strength"].default_value = strength
    bump.inputs["Distance"].default_value = 0.02
    nt.links.new(tex.outputs["Fac"], bump.inputs["Height"])
    nt.links.new(bump.outputs["Normal"], bsdf.inputs["Normal"])


def mat_image(name, img):
    m = bpy.data.materials.new(name)
    nt, bsdf = principled(m)
    uv = nt.nodes.new("ShaderNodeUVMap")
    tx = nt.nodes.new("ShaderNodeTexImage")
    tx.image = img
    tx.interpolation = "Cubic"
    nt.links.new(uv.outputs[0], tx.inputs[0])
    nt.links.new(tx.outputs["Color"], bsdf.inputs["Base Color"])
    shell_defaults(bsdf, sss=0.4)
    set_in(bsdf, "Subsurface Scale", 0.3)
    add_bump(nt, bsdf, 45, 0.05)
    return m


def mat_ramp(name, stops, sss=0.45, rough=0.35, coat=0.5, transmission=0.0, axis="u"):
    """UV u(길이방향)를 따라 색이 바뀌는 재질. stops = [(pos,(r,g,b)), ...]"""
    m = bpy.data.materials.new(name)
    nt, bsdf = principled(m)
    uv = nt.nodes.new("ShaderNodeUVMap")
    sep = nt.nodes.new("ShaderNodeSeparateXYZ")
    ramp = nt.nodes.new("ShaderNodeValToRGB")
    nt.links.new(uv.outputs[0], sep.inputs[0])
    nt.links.new(sep.outputs[0 if axis == "u" else 1], ramp.inputs[0])
    cr = ramp.color_ramp
    cr.interpolation = "LINEAR"
    while len(cr.elements) > 1:
        cr.elements.remove(cr.elements[-1])
    cr.elements[0].position = stops[0][0]
    cr.elements[0].color = (*stops[0][1], 1)
    for p, c in stops[1:]:
        e = cr.elements.new(p)
        e.color = (*c, 1)
    nt.links.new(ramp.outputs[0], bsdf.inputs["Base Color"])
    shell_defaults(bsdf, sss=sss, rough=rough, coat=coat)
    set_in(bsdf, "Transmission Weight", transmission)
    return m


def mat_eye():
    m = bpy.data.materials.new("Eye")
    nt, bsdf = principled(m)
    set_in(bsdf, "Base Color", (0.07, 0.06, 0.055, 1))
    set_in(bsdf, "Roughness", 0.45)
    set_in(bsdf, "Coat Weight", 0.5)
    set_in(bsdf, "Coat Roughness", 0.02)
    # 겹눈 특유의 푸른 광택
    set_in(bsdf, "Sheen Weight", 0.6)
    set_in(bsdf, "Sheen Tint", (0.35, 0.5, 0.8, 1))
    return m


# ---------------------------------------------------------------------------
# 몸 형태 정의
# ---------------------------------------------------------------------------
# 마디 경계 (중심선 길이, cm)
CARA = (0.0, 5.6)
SEGS = [5.6, 7.45, 9.25, 10.95, 12.55, 14.0, 16.25]   # 배마디 1~6 경계
TELSON = (16.0, 19.0)
L_BODY = 19.0
U_OFF = 1.0          # UV u = (t + U_OFF) / (L_BODY + U_OFF)
SEAM_PHASE = -math.pi / 2

# 위아래 반높이 b(t), 좌우 반폭 a(t)
_T = [-0.7, -0.3, 0.0, 0.6, 2.0, 4.0, 5.6, 7.4, 9.2, 10.9, 12.5, 14.0, 15.2, 16.25, 17.5, 19.0]
_B = [0.52, 0.80, 0.90, 1.06, 1.25, 1.38, 1.40, 1.36, 1.27, 1.13, 0.98, 0.80, 0.64, 0.50, 0.30, 0.05]
_A = [0.18, 0.34, 0.44, 0.66, 0.95, 1.02, 1.00, 0.96, 0.90, 0.80, 0.68, 0.55, 0.45, 0.36, 0.26, 0.05]


def uofs(t):
    return (t + U_OFF) / (L_BODY + U_OFF)


def half_h(t):
    return 1.0 * float(np.interp(t, _T, _B))


def half_w(t):
    return 0.84 * float(np.interp(t, _T, _A))


def curvature(t):
    # 등 쪽으로는 살짝 올라가다가 배는 아래로 휘어짐 (사진1처럼 우아한 곡선)
    k = 0.0
    k += 0.018 * math.exp(-((t - 3.0) / 2.0) ** 2)
    k -= 0.125 * smoothstep(6.5, 9.5, t) * (1 - smoothstep(15.5, 17.5, t))
    k -= 0.08 * smoothstep(13.0, 15.0, t) * (1 - smoothstep(16.0, 17.0, t))
    return k


def build_spine(n=800):
    ts = np.linspace(-1.0, L_BODY + 0.5, n)
    dt = ts[1] - ts[0]
    th = 0.06
    p = np.array([0.0, 0.0, 0.0])
    pts, ths = [], []
    for t in ts:
        pts.append(p.copy())
        ths.append(th)
        th += curvature(t) * dt
        p = p + np.array([math.cos(th), 0, math.sin(th)]) * dt
    pts = np.array(pts)
    # t=0 이 원점이 되도록 이동
    pts -= np.array([np.interp(0, ts, pts[:, 0]), 0, np.interp(0, ts, pts[:, 2])])
    return ts, pts, np.array(ths)


SPINE_T, SPINE_P, SPINE_TH = build_spine()


def spine_at(t):
    x = np.interp(t, SPINE_T, SPINE_P[:, 0])
    z = np.interp(t, SPINE_T, SPINE_P[:, 2])
    th = np.interp(t, SPINE_T, SPINE_TH)
    T = np.array([math.cos(th), 0, math.sin(th)])
    N = np.array([-math.sin(th), 0, math.cos(th)])
    B = np.array([0, -1.0, 0])  # T x N
    return np.array([x, 0, z]), T, N, B


def body_point(t, side, up):
    """몸 좌표 (t, 옆, 위) → 월드 좌표. side>0 = 카메라 쪽(-Y)."""
    p, T, N, B = spine_at(t)
    return p + B * side + N * up


def section_shape(t, phi, scale=1.0, keel=0.0, pleura=0.0, angular=0.0):
    """새우 단면.
    위쪽: 둥근 등.  아래쪽: 옆판(pleura)이 바깥에서 아래로 늘어지고,
    그 안쪽은 배 밑판(sternum)으로 비스듬히 올라감 → 옆에서 보면 마디마다 둥근 치맛자락.
    pleura: 옆판이 내려오는 깊이(반높이 b 대비)."""
    a, b = half_w(t) * scale, half_h(t) * scale
    c, s = math.cos(phi), math.sin(phi)
    if s >= 0:
        # angular>0 이면 등이 지붕처럼 각지고 옆면에 세로 능선(carina)이 생김
        e = 2.2 - 0.75 * angular
        x = a * math.copysign(abs(c) ** (2 / e), c)
        y = b * abs(s) ** (2 / e)
        y += keel * math.exp(-(c / 0.10) ** 2)   # 등 용골
        # 옆 능선: 등에서 옆으로 내려오는 중간쯤 살짝 튀어나온 모서리
        ridge = angular * 0.07 * math.exp(-((abs(c) - 0.55) / 0.07) ** 2)
        x += math.copysign(ridge * a, c)
        y += ridge * b * 0.6
        return x, y
    q = abs(s)                       # 0 = 옆구리, 1 = 배 한가운데
    sg = 1.0 if c >= 0 else -1.0
    edge = 0.72                      # 옆판 가장자리에 해당하는 q
    low = 1.0 + pleura               # 옆판 끝 깊이
    stern = 0.62                     # 배 밑판 높이
    if q <= edge:
        r = q / edge
        x = a * (1 - 0.18 * r * r)
        y = -b * low * math.sin(0.5 * math.pi * r) ** 0.9
    else:
        r = (q - edge) / (1 - edge)
        r2 = r * r * (3 - 2 * r)
        x = a * 0.82 * (1 - r) ** 0.8
        y = -b * (low - (low - stern) * r2)
    return sg * x, y


# ---------------------------------------------------------------------------
# 줄무늬 텍스처 (몸통 UV: u = t / L_BODY, v = 둘레 각/2π, v=0.25 가 등)
# ---------------------------------------------------------------------------
def make_body_texture(W=4096, H=1024):
    u = (np.arange(W) + 0.5) / W
    v = (np.arange(H) + 0.5) / H
    U, V = np.meshgrid(u, v)
    t = U * (L_BODY + U_OFF) - U_OFF
    phi = V * 2 * np.pi + SEAM_PHASE   # 이음매는 배 밑(보이지 않는 쪽)
    zl = np.sin(phi)                         # +1 등, -1 배
    cl = np.cos(phi)                         # 좌/우

    # 바탕: 반투명한 연살구빛, 배쪽은 푸르스름한 흰빛, 옆구리는 노르스름
    base = np.zeros((H, W, 3))
    dorsal = np.array([0.78, 0.58, 0.44])
    flank = np.array([0.84, 0.68, 0.52])
    ventral = np.array([0.78, 0.80, 0.84])
    wd = smoothstep(-0.1, 0.9, zl)[..., None]
    wv = smoothstep(0.0, -0.9, zl)[..., None]
    base = flank * (1 - wd - wv) + dorsal * wd + ventral * wv

    # 미세한 색소포 얼룩
    def fbm(shape, octaves=4, scale=8):
        acc = np.zeros(shape)
        amp = 1.0
        for o in range(octaves):
            sh = (max(2, shape[0] // (scale * 2 ** (octaves - o))) + 1,
                  max(2, shape[1] // (scale * 2 ** (octaves - o))) + 1)
            g = rng.standard_normal(sh)
            yi = np.linspace(0, sh[0] - 1, shape[0])
            xi = np.linspace(0, sh[1] - 1, shape[1])
            gy = np.array([np.interp(xi, np.arange(sh[1]), row) for row in g])
            full = np.array([np.interp(yi, np.arange(sh[0]), gy[:, j]) for j in range(shape[1])]).T
            acc += full * amp
            amp *= 0.5
        return acc / 1.9

    noise = fbm((H, W), 4, 4)
    edge_noise = fbm((H, W), 3, 16)

    stripe = np.zeros((H, W))

    def band(center, width, soft=0.06):
        d = np.abs(t - center)
        return 1 - smoothstep(width / 2 - soft, width / 2 + soft, d)

    # 갑각(머리가슴): 등 앞쪽 위에서 뒤아래로 비스듬히 내려가는 넓은 띠
    for c, w in [(0.9, 0.34), (2.35, 0.48), (3.85, 0.48), (5.05, 0.30)]:
        shift = 0.75 * (1 - zl) + 0.12 * edge_noise
        center = c + shift
        stripe = np.maximum(stripe, band(center - 0.0, w, 0.07) * smoothstep(-0.95, -0.35, zl)
                            * (t < CARA[1] + 0.1))

    # 배마디: 각 마디마다 굵은 띠 + 얇은 띠, 배 쪽으로 가며 가늘어짐
    for i in range(6):
        s0, s1 = SEGS[i], SEGS[i + 1]
        Ls = s1 - s0
        slant = -0.10 * (1 - zl) * Ls          # 아래로 갈수록 살짝 앞으로
        taper = 0.55 + 0.45 * smoothstep(-0.8, 0.6, zl)
        c1 = s0 + 0.42 * Ls + slant + 0.06 * edge_noise
        stripe = np.maximum(stripe, band(c1, 0.40 * Ls * taper, 0.06) * smoothstep(-0.92, -0.5, zl))
        c2 = s0 + 0.86 * Ls + slant + 0.04 * edge_noise
        stripe = np.maximum(stripe, 0.85 * band(c2, 0.11 * Ls * taper, 0.03) * smoothstep(-0.7, -0.2, zl))
        # 마디 앞쪽(겹치는 부분)은 살짝 진하게
        stripe = np.maximum(stripe, 0.35 * band(s0 + 0.06, 0.12, 0.04))

    # 꼬리마디(telson): 등쪽에 가는 줄
    stripe = np.maximum(stripe, 0.7 * band(17.0, 0.35, 0.08) * smoothstep(-0.2, 0.4, zl))

    stripe = np.clip(stripe * (0.9 + 0.15 * noise), 0, 1)

    # 줄무늬 색: 적갈색, 아래쪽은 푸른/보랏빛이 섞임
    brown = np.array([0.30, 0.10, 0.05])
    dark = np.array([0.16, 0.05, 0.03])
    blue = np.array([0.20, 0.22, 0.42])
    blue_w = (smoothstep(0.4, -0.6, zl) * 0.55)[..., None]
    core = smoothstep(0.55, 1.0, stripe)[..., None]
    scol = brown * (1 - core) + dark * core
    scol = scol * (1 - blue_w) + blue * blue_w

    s = stripe[..., None]
    col = base * (1 - s) + scol * s
    # 아주 작은 점무늬
    speck = (rng.random((H, W)) > 0.995).astype(float)
    col *= (1 - 0.25 * speck[..., None] * smoothstep(-0.3, 0.5, zl)[..., None])
    col *= (0.94 + 0.06 * noise[..., None])
    col = np.clip(col, 0, 1)

    img = bpy.data.images.new("PrawnBodyTex", W, H, alpha=False)
    img.colorspace_settings.name = "sRGB"
    rgba = np.concatenate([col, np.ones((H, W, 1))], axis=2).astype(np.float32)
    img.pixels.foreach_set(rgba.ravel())
    img.update()
    path = os.path.join(HERE, "prawn_body_texture.png")
    img.filepath_raw = path
    img.file_format = "PNG"
    img.save()
    img.pack()
    return img


# ---------------------------------------------------------------------------
# 각 부위
# ---------------------------------------------------------------------------
def body_shell(name, t0, t1, mat, root, n=60, tuck=0.93, flare=1.03, keel=0.0, ring=56,
               cap_start=False, cap_end=False, keel_fn=None, pleura_fn=None, angular_fn=None):
    ts = np.linspace(t0, t1, n)
    pts = np.array([spine_at(t)[0] for t in ts])
    fr = [np.array(x) for x in zip(*[spine_at(t)[1:] for t in ts])]

    def sec(i, s, phi):
        # 앞쪽은 살짝 작게(앞 마디 밑으로 들어감), 뒤 가장자리는 약간 벌어짐
        sc = tuck + (1 - tuck) * smoothstep(0.0, 0.3, s)
        sc *= 1 + (flare - 1) * smoothstep(0.75, 1.0, s)
        k = keel_fn(ts[i]) if keel_fn else keel
        pl = pleura_fn(s, ts[i]) if pleura_fn else 0.0
        ang = angular_fn(ts[i]) if angular_fn else 0.0
        return section_shape(ts[i], phi, sc, k, pl, ang)

    ob = tube(name, pts, sec, ring=ring, u_range=(uofs(t0), uofs(t1)),
              cap_start=cap_start, cap_end=cap_end, mat=mat, parent=root,
              frames_override=(fr[0], fr[1], fr[2]), phase=SEAM_PHASE)
    sol = ob.modifiers.new("Shell", "SOLIDIFY")
    sol.thickness = 0.012
    sol.offset = -1
    sub = ob.modifiers.new("Smooth", "SUBSURF")
    sub.levels = 1
    sub.render_levels = 2
    return ob


def make_body(root, body_mat):
    parts = []

    # 갑각: 뒤쪽 가장자리가 첫 배마디를 덮음
    def cara_keel(t):
        return 0.16 * smoothstep(-0.5, 0.8, t) * (1 - smoothstep(4.8, 5.7, t))
    parts.append(body_shell("Carapace", -0.3, CARA[1] + 0.15, body_mat, root, n=80,
                            tuck=1.0, flare=1.015, keel_fn=cara_keel, cap_start=True,
                            pleura_fn=lambda s, t: 0.22 * smoothstep(-0.3, 1.2, t),
                            angular_fn=lambda t: 1.0 - 0.6 * smoothstep(3.5, 5.6, t)))
    # 배마디 1~6
    for i in range(6):
        t0 = SEGS[i] - 0.28
        t1 = SEGS[i + 1] + 0.02
        keel = 0.0 if i < 3 else 0.06 + 0.03 * (i - 3)
        depth = [0.34, 0.36, 0.34, 0.28, 0.20, 0.08][i]

        def lobe(s, t, d=depth):
            # 마디 가운데가 가장 깊고 이음부는 얕은 둥근 치맛자락
            return d * math.sin(math.pi * min(1.0, max(0.0, (s - 0.02) / 0.96))) ** 0.55
        parts.append(body_shell(f"Abdomen_{i + 1}", t0, t1, body_mat, root, n=48,
                                tuck=0.975, flare=1.01, keel=keel, pleura_fn=lobe))
    # 꼬리마디(telson) — 납작하고 뾰족함
    ts = np.linspace(TELSON[0], TELSON[1], 40)
    pts = np.array([spine_at(t)[0] for t in ts])
    fr = [np.array(x) for x in zip(*[spine_at(t)[1:] for t in ts])]

    def tsec(i, s, phi):
        t = ts[i]
        a = 0.38 * (1 - s) ** 0.9 + 0.02
        b = 0.30 * (1 - s) ** 1.1 + 0.02
        c, sn = math.cos(phi), math.sin(phi)
        y = b * sn + (0.06 * (1 - s) * math.exp(-(c / 0.15) ** 2) if sn > 0 else 0)
        return a * c, y
    tel = tube("Telson", pts, tsec, ring=32, u_range=(uofs(TELSON[0]), uofs(TELSON[1])),
               cap_start=False, cap_end=True, mat=body_mat, parent=root,
               frames_override=(fr[0], fr[1], fr[2]), phase=SEAM_PHASE)
    tel.modifiers.new("Smooth", "SUBSURF").levels = 1
    parts.append(tel)
    return parts


def make_rostrum(root, mat):
    """이마뿔 + 등 능선(post-rostral carina).
    높은 칼날 모양으로 앞쪽이 살짝 위로 휘고, 위 가장자리에 앞을 향한 톱니 9개, 아래 톱니 1개.
    등 능선은 갑각 뒤쪽까지 이어짐."""
    x_back = 5.0      # 갑각 위 능선이 시작하는 위치(t)
    x_tip = -3.6      # 이마뿔 끝(갑각 앞끝 기준, 앞쪽이 -)
    xs = np.linspace(x_back, x_tip, 700)
    s = (x_back - xs) / (x_back - x_tip)          # 0 = 뒤, 1 = 끝
    p0, T0, N0, _ = spine_at(0)
    base0 = p0 + N0 * half_h(0)
    ctr = []
    for x in xs:
        if x >= 0:
            p, T, N, B = spine_at(x)
            q = p + N * (half_h(x) + 0.16 * smoothstep(-0.5, 0.8, x) * (1 - smoothstep(4.8, 5.7, x)) - 0.03)
            ctr.append((q[0], q[2]))
        else:
            # 앞으로 뻗으며 끝이 위로 들림
            ctr.append((base0[0] + x, base0[2] + 0.10 + 0.03 * x + 0.045 * x * x))
    ctr = np.array(ctr)
    xw, zc = ctr[:, 0], ctr[:, 1]

    # 칼날 높이: 갑각 위 능선은 낮고, 이마뿔 밑동(눈 위)에서 가장 깊고, 끝으로 가늘어짐
    s0 = (x_back - 0.0) / (x_back - x_tip)        # 갑각 앞끝에 해당하는 s
    crest = 0.10 + 0.12 * smoothstep(0.0, s0, s)
    blade = 0.80 * (1 - smoothstep(s0, 1.0, s) ** 0.7)
    height = np.where(s < s0, crest, np.maximum(blade, 0.04)) + 0.04 * smoothstep(s0 - 0.15, s0, s)

    # 톱니: 갑각 위 2개 + 이마뿔 위 7개, 앞을 향함
    teeth = np.zeros_like(s)
    tooth_pos = list(np.linspace(s0 - 0.16, s0 - 0.04, 2)) + list(np.linspace(s0 + 0.03, 0.88, 7))
    w = 0.042
    for tp in tooth_pos:
        d = s - tp
        rise = np.clip((d + w) / w, 0, 1) ** 1.6       # 뒤쪽은 완만히 올라가고
        drop = d < 0.006                                # 앞쪽은 뚝 떨어짐
        teeth = np.maximum(teeth, np.where((d > -w) & drop, rise, 0.0))
    tooth_h = 0.26 * (1 - 0.4 * s)
    top_z = zc + height * 0.35 + teeth * tooth_h
    bot_z = zc - height * 0.65
    # 아래 톱니 1개
    d = s - 0.84
    bot_z -= np.clip((d + 0.04) / 0.04, 0, 1) * ((d > -0.04) & (d < 0.004)) * 0.12
    # 끝을 뾰족하게
    taper = 1 - smoothstep(0.93, 1.0, s)
    mid = (top_z + bot_z) / 2
    top_z = mid + (top_z - mid) * np.maximum(taper, 0.02)
    bot_z = mid + (bot_z - mid) * np.maximum(taper, 0.02)
    # 갑각 쪽 아래는 몸 안으로 파묻음
    bot_z = np.where(s < s0, bot_z - 0.35, bot_z - 0.30 * (1 - smoothstep(s0, s0 + 0.08, s)))

    bm = bmesh.new()
    # 위 가장자리는 얇고(칼날), 아래쪽이 두꺼움
    th_top = 0.006
    th_bot = lambda ss: 0.045 * (1 - 0.7 * ss) + 0.008
    rows = []
    for sign in (1, -1):
        rt, rb = [], []
        for i, x in enumerate(xw):
            rt.append(bm.verts.new((x, th_top * sign, top_z[i])))
            rb.append(bm.verts.new((x, th_bot(s[i]) * sign, bot_z[i])))
        rows.append((rt, rb))
    (t0_, b0_), (t1_, b1_) = rows
    for i in range(len(xw) - 1):
        bm.faces.new([t0_[i], t0_[i + 1], b0_[i + 1], b0_[i]])
        bm.faces.new([t1_[i + 1], t1_[i], b1_[i], b1_[i + 1]])
        bm.faces.new([t0_[i], t1_[i], t1_[i + 1], t0_[i + 1]])
        bm.faces.new([b0_[i + 1], b1_[i + 1], b1_[i], b0_[i]])
    me = bpy.data.meshes.new("Rostrum")
    bm.to_mesh(me)
    bm.free()
    me.polygons.foreach_set("use_smooth", [True] * len(me.polygons))
    uvl = me.uv_layers.new(name="UVMap")
    uvs = []
    for poly in me.polygons:
        for li in poly.loop_indices:
            co = me.vertices[me.loops[li].vertex_index].co
            uvs.append(((x_back - co.x) / (x_back - x_tip), 0.5))
    uvl.data.foreach_set("uv", np.array(uvs, np.float32).ravel())
    ob = bpy.data.objects.new("Rostrum", me)
    bpy.context.collection.objects.link(ob)
    me.materials.append(mat)
    ob.parent = root
    return ob


def make_carapace_spines(root, mat):
    """갑각 앞쪽 가시: 더듬이가시(antennal)와 간가시(hepatic)."""
    for side in (1, -1):
        for name, t, up, ln in (("AntennalSpine", -0.2, 0.15, 0.45), ("HepaticSpine", 1.3, -0.1, 0.22)):
            a = half_w(t) * (1.0 if t > 0 else 1.1)
            base = body_point(t, a * side * 0.98, up * half_h(t))
            tip = base + np.array([-ln, -0.05 * side, 0.02])
            limb(f"{name}_{side}", [base + np.array([0.12, 0, 0]), base, tip], 0.07, 0.005, mat, root,
                 n=12, ring=8)


def limb(name, ctrl, r0, r1, mat, root, n=60, ring=12, flat=1.0, up=(0, 0, 1),
         joints=(), joint_bulge=0.25):
    pts = catmull(ctrl, n)
    jpos = list(joints)

    def sec(i, s, phi):
        r = r0 + (r1 - r0) * s
        for j in jpos:
            r *= 1 + joint_bulge * math.exp(-((s - j) / 0.025) ** 2)
        return math.cos(phi) * r, math.sin(phi) * r * flat
    return tube(name, pts, sec, up_hint=up, ring=ring, mat=mat, parent=root)


def mirror_y(ctrl):
    return [(x, -y, z) for (x, y, z) in ctrl]


def make_eyes(root, eye_mat, stalk_mat):
    for side in (1, -1):
        base = body_point(0.0, 0.22 * side, 0.18)
        tip = np.array([base[0] - 0.42, base[1] - 0.36 * side, base[2] + 0.06])
        limb(f"EyeStalk_{side}", [base, (base + tip) / 2 + np.array([0, 0, 0.04]), tip],
             0.17, 0.2, stalk_mat, root, n=12, ring=14)
        bpy.ops.mesh.primitive_uv_sphere_add(segments=40, ring_count=24, radius=0.34,
                                             location=tuple(tip + np.array([-0.2, -0.08 * side, 0.0])))
        eye = bpy.context.active_object
        eye.name = f"Eye_{side}"
        eye.scale = (1.12, 0.95, 1.0)
        eye.data.materials.append(eye_mat)
        bpy.ops.object.shade_smooth()
        eye.parent = root


def make_antennae(root, ant_mat, scale_mat, pedu_mat):
    # 더듬이비늘(scaphocerite): 넓적한 잎 모양 판, 앞으로 뻗음
    for side in (1, -1):
        y = 0.38 * side
        base = body_point(0.2, 0.42 * side, -0.25)
        ctrl = [base, base + np.array([-1.0, -0.12 * side, 0.08]),
                base + np.array([-2.0, -0.2 * side, 0.06]),
                base + np.array([-2.55, -0.22 * side, 0.0])]
        pts = catmull(ctrl, 50)
        outline = lambda s: 0.05 + 0.20 * math.sin(math.pi * min(1, s * 1.05) ** 0.8) ** 0.8
        flat_blade(f"AntennalScale_{side}", outline, pts, up_hint=(0, 0.35 * side, 1.0),
                   thickness=0.03, mat=scale_mat, parent=root)

        # 제1더듬이(antennule): 짧은 자루 + 두 가닥
        b1 = body_point(0.05, 0.18 * side, 0.15)
        ped = [b1, b1 + np.array([-0.8, -0.1 * side, 0.12]), b1 + np.array([-1.6, -0.18 * side, 0.2])]
        limb(f"AntennulePeduncle_{side}", ped, 0.08, 0.05, pedu_mat, root, n=20, ring=10)
        tip = np.array(ped[-1])
        for k, (dz, dy, ln) in enumerate([(0.35, 0.1, 2.3), (-0.05, 0.25, 1.9)]):
            c = [tip, tip + np.array([-0.6, -dy * side, dz * 0.6]),
                 tip + np.array([-ln * 0.7, -dy * 1.5 * side, dz]),
                 tip + np.array([-ln, -dy * 2 * side, dz * 0.8 - 0.2])]
            limb(f"AntennuleFlagellum_{side}_{k}", c, 0.035, 0.008, ant_mat, root, n=40, ring=6)

    # 제2더듬이(antenna): 몸보다 훨씬 긴 채찍, 앞으로 뻗었다가 몸 아래로 휘어 꼬리까지
    paths = {
        1: [(-0.2, -0.05, -0.35), (-1.6, -0.6, -0.15), (-3.6, -0.95, -0.4), (-5.2, -1.1, -1.5),
            (-5.6, -1.1, -3.4), (-4.2, -1.0, -5.2), (-0.5, -0.8, -6.3), (5.0, -0.6, -6.9),
            (11.0, -0.5, -7.0), (17.5, -0.6, -6.6), (23.0, -0.8, -5.6), (26.5, -1.0, -4.6)],
        -1: [(-0.2, 0.05, -0.35), (-1.7, 0.5, -0.05), (-3.9, 0.8, -0.2), (-5.9, 0.9, -1.1),
             (-6.6, 1.0, -3.0), (-5.6, 1.0, -5.2), (-2.0, 0.9, -6.6), (4.0, 0.8, -7.4),
             (10.5, 0.7, -7.7), (17.0, 0.8, -7.3), (22.0, 1.0, -6.6), (25.0, 1.1, -6.2)],
    }
    for side, ctrl in paths.items():
        base = body_point(0.25, 0.30 * side, -0.35)
        ctrl = [tuple(np.array(c) + np.array([0, 0, 0])) for c in ctrl]
        ctrl[0] = tuple(base)
        # 굵은 자루 부분
        limb(f"AntennaPeduncle_{side}", [base, base + np.array([-0.7, -0.25 * side, 0.08]),
                                         base + np.array([-1.3, -0.45 * side, 0.12])],
             0.085, 0.06, pedu_mat, root, n=16, ring=10)
        ctrl[0] = tuple(base + np.array([-1.3, -0.45 * side, 0.12]))
        limb(f"Antenna_{side}", ctrl, 0.065, 0.006, ant_mat, root, n=400, ring=8)


def leg_ctrl(t_attach, side, length, fwd, spread, lift=0.0):
    """걷는다리 제어점: 몸 밑에서 시작해 무릎을 굽히고 아래·앞으로."""
    base = body_point(t_attach, 0.14 * side, -half_h(t_attach) * 0.62)
    out = -side  # 월드 Y 방향 (side=+1 → -Y)
    L = length
    p1 = base + np.array([-0.15 * fwd * L, out * 0.25 * spread, -0.18 * L])            # coxa
    p2 = p1 + np.array([-0.30 * fwd * L, out * 0.30 * spread, -0.22 * L + lift])        # merus
    p3 = p2 + np.array([-0.22 * fwd * L - 0.05 * L, out * 0.12 * spread, -0.28 * L])    # carpus
    p4 = p3 + np.array([-0.12 * fwd * L - 0.08 * L, out * 0.05 * spread, -0.18 * L])    # propodus/dactyl
    return [base, p1, p2, p3, p4]


def make_legs(root, leg_mat, claw_mat):
    # 제3턱다리(3rd maxilliped): 길게 앞으로 뻗음
    for side in (1, -1):
        base = body_point(0.6, 0.25 * side, -half_h(0.6) * 0.7)
        c = [base, base + np.array([-0.6, -0.12 * side, -0.45]),
             base + np.array([-1.4, -0.16 * side, -0.75]),
             base + np.array([-2.2, -0.16 * side, -0.85]),
             base + np.array([-2.7, -0.14 * side, -0.78])]
        limb(f"Maxilliped3_{side}", c, 0.06, 0.02, leg_mat, root, n=50, ring=10,
             joints=(0.3, 0.6))

    specs = [  # t,   length, fwd, spread, chela
        (1.55, 2.0, 1.10, 0.30, True),
        (2.35, 2.3, 0.90, 0.32, True),
        (3.15, 2.6, 0.65, 0.34, True),
        (3.95, 2.8, 0.40, 0.36, False),
        (4.75, 2.9, 0.20, 0.38, False),
    ]
    for li, (t, L, fwd, spread, chela) in enumerate(specs):
        for side in (1, -1):
            # 좌우를 조금 다르게 — 똑같은 대칭은 부자연스러움
            jitter = 0.08 * rng.standard_normal()
            c = leg_ctrl(t, side, L * (1 + 0.03 * side), fwd + jitter, spread)
            limb(f"Pereiopod{li + 1}_{side}", c, 0.065, 0.02, leg_mat, root, n=60, ring=10,
                 joints=(0.22, 0.48, 0.72), joint_bulge=0.08)
            if chela:
                tip = np.array(c[-1])
                d = tip - np.array(c[-2])
                d /= np.linalg.norm(d)
                perp = np.cross(d, np.array([0, 1.0, 0]))
                for k, sgn in enumerate((1, -1)):
                    cc = [tip - d * 0.18, tip + d * 0.08 + perp * 0.04 * sgn, tip + d * 0.28 + perp * 0.015 * sgn]
                    limb(f"Chela{li + 1}_{side}_{k}", cc, 0.03, 0.008, claw_mat, root, n=14, ring=8)


def make_pleopods(root, mat):
    """헤엄다리: 배마디 1~5 아래. 짧은 자루 + 잎 모양 두 갈래, 옆판 밑에 반쯤 가려짐."""
    for i in range(5):
        t = (SEGS[i] + SEGS[i + 1]) / 2
        p, T, N, B = spine_at(t)
        hb = half_h(t)
        for side in (1, -1):
            base = p - N * hb * 0.60 + B * 0.10 * side
            down = -N
            fwd = -T
            L = 0.85 - 0.05 * i
            ped_end = base + down * L * 0.75 + fwd * L * 0.15
            limb(f"PleopodBase{i + 1}_{side}", [base, base + down * 0.3, ped_end],
                 0.10, 0.07, mat, root, n=14, ring=10, flat=0.5, up=tuple(T))
            for k, (a, ln, w) in enumerate([(0.35, 1.9, 0.12), (0.15, 1.6, 0.10)]):
                d2 = down * math.cos(a) + fwd * math.sin(a) + fwd * 0.25
                d2 /= np.linalg.norm(d2)
                end = ped_end + d2 * ln * (1 - 0.06 * i) + B * 0.04 * side * (k * 2 - 1)
                mid = (ped_end + end) / 2 - fwd * 0.06
                pts = catmull([ped_end, mid, end], 24)
                outline = lambda s_, w=w: w * math.sin(math.pi * min(1.0, 0.15 + 0.85 * s_)) ** 0.7 + 0.01
                flat_blade(f"PleopodRamus{i + 1}_{side}_{k}", outline, pts, up_hint=tuple(T),
                           thickness=0.02, ring=14, mat=mat, parent=root)


def make_tailfan(root, mat_uro):
    """꼬리부채: 좌우 각각 내지·외지 2장. 꼬리마디 양옆으로 뒤를 향해 펼침.
    노랑-파랑-적갈 띠."""
    t0 = SEGS[6] - 0.15
    p, T, N, B = spine_at(t0)
    blades = [  # side, 각도(+는 등쪽), 길이, 폭, 옆 오프셋
        (1, 0.42, 3.3, 0.48, 0.16),
        (1, 0.16, 3.1, 0.40, 0.08),
        (-1, 0.16, 3.1, 0.40, 0.08),
        (-1, 0.42, 3.3, 0.48, 0.16),
    ]
    for idx, (side, ang, ln, wid, off) in enumerate(blades):
        # 부채는 거의 수평면(T,B)에 펼쳐지고, 살짝 아래로 숙임
        plane_out = B * side * 0.75 + N * 0.66
        plane_out /= np.linalg.norm(plane_out)
        d = T * math.cos(ang) + plane_out * math.sin(ang) - N * 0.12
        d /= np.linalg.norm(d)
        start = p + B * side * off
        bend = np.cross(d, B) * 0.05
        ctrl = [start, start + d * ln * 0.5 + bend, start + d * ln]
        pts = catmull(ctrl, 50)
        outline = lambda s, w=wid: w * (math.sin(math.pi * (0.06 + 0.94 * s ** 1.3)) ** 0.7) * (0.45 + 0.55 * s) + 0.025
        w_axis = np.cross(d, np.cross(plane_out, d))  # 부채 평면 안에서 d에 수직
        flat_blade(f"Uropod_{idx}", outline, pts, up_hint=tuple(w_axis), thickness=0.04,
                   mat=mat_uro, parent=root)


# ---------------------------------------------------------------------------
# 장면: 조명·카메라·렌더
# ---------------------------------------------------------------------------
def setup_world(dark=True):
    w = bpy.data.worlds.new("World")
    bpy.context.scene.world = w
    w.use_nodes = True
    bg = w.node_tree.nodes.get("Background")
    if dark:
        bg.inputs[0].default_value = (0.0, 0.0, 0.0, 1)
        bg.inputs[1].default_value = 0.0
    else:
        bg.inputs[0].default_value = (1, 1, 1, 1)
        bg.inputs[1].default_value = 1.0


def area_light(name, loc, target, power, size, color=(1, 1, 1)):
    ld = bpy.data.lights.new(name, "AREA")
    ld.energy = power
    ld.shape = "DISK"
    ld.size = size
    ld.color = color
    ob = bpy.data.objects.new(name, ld)
    bpy.context.collection.objects.link(ob)
    ob.location = loc
    d = Vector(target) - Vector(loc)
    ob.rotation_euler = d.to_track_quat("-Z", "Y").to_euler()
    return ob


def setup_lights():
    c = (9, 0, -1)
    area_light("Key", (-6, -24, 24), c, 11000, 22, (1.0, 0.97, 0.92))
    area_light("Fill", (14, -28, -10), c, 2600, 26, (0.85, 0.9, 1.0))
    area_light("Rim", (16, 20, 12), c, 7000, 10, (1.0, 0.95, 0.9))
    area_light("Top", (8, 6, 30), c, 1200, 24)


def setup_camera(view):
    cam_d = bpy.data.cameras.new("Cam")
    cam = bpy.data.objects.new("Camera", cam_d)
    bpy.context.collection.objects.link(cam)
    bpy.context.scene.camera = cam
    if view == "side":
        cam.location = (9.5, -80, 0.5)
        tgt = (9.5, 0, -2.2)
        cam_d.lens = 85
    elif view == "three":
        cam.location = (-38, -52, 22)
        tgt = (8.0, 0, -1.8)
        cam_d.lens = 75
    elif view == "top":
        cam.location = (9.0, -3, 52)
        tgt = (9.0, 0, -1)
        cam_d.lens = 75
    elif view == "headside":
        cam.location = (0.3, -26, 1.2)
        tgt = (0.3, 0, -0.4)
        cam_d.lens = 85
    elif view == "close":
        cam.location = (9.0, -46, 1.0)
        tgt = (9.0, 0, -1.2)
        cam_d.lens = 85
    else:  # head close-up
        cam.location = (-16, -30, 9)
        tgt = (0.5, 0, -0.5)
        cam_d.lens = 85
    d = Vector(tgt) - Vector(cam.location)
    cam.rotation_euler = d.to_track_quat("-Z", "Y").to_euler()
    cam_d.dof.use_dof = view == "head"
    cam_d.dof.focus_distance = d.length
    cam_d.dof.aperture_fstop = 5.6
    cam_d.clip_start = 0.5
    return cam


def setup_render(quick):
    sc = bpy.context.scene
    sc.render.engine = "CYCLES"
    sc.cycles.device = "CPU"
    sc.cycles.samples = 48 if quick else 256
    sc.cycles.use_denoising = True
    sc.cycles.max_bounces = 8
    sc.render.resolution_x = 1100 if quick else 2400
    sc.render.resolution_y = 650 if quick else 1420
    sc.render.film_transparent = False
    sc.view_settings.view_transform = "AgX"
    sc.view_settings.look = "AgX - Medium High Contrast"
    sc.unit_settings.system = "METRIC"
    sc.unit_settings.scale_length = 0.01


# ---------------------------------------------------------------------------
def build():
    reset_scene()
    root = bpy.data.objects.new("KurumaPrawn", None)
    bpy.context.collection.objects.link(root)

    body_tex = make_body_texture(2048 if QUICK else 4096, 512 if QUICK else 1024)
    body_mat = mat_image("PrawnShell", body_tex)

    pale_leg = (0.90, 0.88, 0.80)
    leg_mat = mat_ramp("Legs", [(0.0, (0.85, 0.50, 0.35)), (0.2, (0.92, 0.86, 0.74)),
                                (0.5, (0.62, 0.78, 0.96)), (0.75, (1.0, 0.82, 0.18)),
                                (1.0, (0.98, 0.72, 0.10))], sss=0.5, coat=0.4, transmission=0.3)
    claw_mat = mat_ramp("Chela", [(0.0, (1.0, 0.78, 0.12)), (1.0, (0.95, 0.68, 0.08))], sss=0.3)
    pleo_mat = mat_ramp("Pleopods", [(0.0, (0.80, 0.55, 0.40)), (0.35, (0.95, 0.80, 0.30)),
                                     (0.7, (0.75, 0.82, 0.35)), (1.0, (0.55, 0.72, 0.85))],
                        sss=0.5, transmission=0.45)
    ant_mat = mat_ramp("Antenna", [(0.0, (0.70, 0.28, 0.20)), (0.3, (0.80, 0.42, 0.34)),
                                   (1.0, (0.88, 0.66, 0.58))], sss=0.3, coat=0.4)
    pedu_mat = mat_ramp("Peduncle", [(0.0, (0.78, 0.50, 0.36)), (1.0, (0.70, 0.36, 0.24))], sss=0.3)
    scale_mat = mat_ramp("AntennalScale", [(0.0, (0.72, 0.46, 0.34)), (0.6, (0.82, 0.66, 0.56)),
                                           (1.0, (0.62, 0.32, 0.24))], sss=0.3, transmission=0.15)
    rostrum_mat = mat_ramp("Rostrum", [(0.0, (0.55, 0.30, 0.20)), (0.45, (0.50, 0.22, 0.12)),
                                       (0.62, (0.30, 0.09, 0.05)), (0.80, (0.42, 0.16, 0.10)),
                                       (1.0, (0.70, 0.48, 0.40))], sss=0.08)
    uro_mat = mat_ramp("Uropod", [(0.0, (0.80, 0.55, 0.40)), (0.32, (0.82, 0.58, 0.40)),
                                  (0.42, (1.00, 0.78, 0.05)), (0.58, (0.98, 0.70, 0.03)),
                                  (0.66, (0.06, 0.12, 0.55)), (0.82, (0.10, 0.08, 0.40)),
                                  (0.90, (0.45, 0.06, 0.04)), (1.0, (0.30, 0.04, 0.03))],
                       sss=0.1, coat=0.7)
    eye_mat = mat_eye()

    make_body(root, body_mat)
    make_rostrum(root, rostrum_mat)
    make_carapace_spines(root, rostrum_mat)
    make_eyes(root, eye_mat, pedu_mat)
    make_antennae(root, ant_mat, scale_mat, pedu_mat)
    make_legs(root, leg_mat, claw_mat)
    make_pleopods(root, pleo_mat)
    make_tailfan(root, uro_mat)

    setup_world(dark=True)
    setup_lights()
    setup_render(QUICK)
    setup_camera("side")
    return root


if __name__ == "__main__":
    build()
    out_dir = os.path.join(HERE, "renders")
    os.makedirs(out_dir, exist_ok=True)
    if DO_RENDER:
        views = ["side", "close", "three", "head", "top"] if VIEW == "all" else [VIEW]
        sc = bpy.context.scene
        for v in views:
            if sc.camera:
                bpy.data.objects.remove(sc.camera, do_unlink=True)
            setup_camera(v)
            sc.render.filepath = os.path.join(out_dir, f"prawn_{v}{'_quick' if QUICK else ''}.png")
            bpy.ops.render.render(write_still=True)
            print("rendered", sc.render.filepath)
        if sc.camera:
            bpy.data.objects.remove(sc.camera, do_unlink=True)
        setup_camera("side")
    bpy.ops.wm.save_as_mainfile(filepath=os.path.join(HERE, "kuruma_prawn.blend"), compress=True)
    print("saved blend")
