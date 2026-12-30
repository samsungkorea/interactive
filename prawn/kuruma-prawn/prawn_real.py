"""
보리새우(Marsupenaeus japonicus) — 사진 윤곽 기반 사실적 모델 (v2)

옆모습 사진(reference/side_profile.json, 600x209 px)에서 뽑은 등·배 윤곽과
사진에서 읽은 마디 경계·이마뿔·꼬리부채 위치를 그대로 써서 형태를 만든다.
좌표: 사진 px → 월드 cm.  X = (px - 300) * S,  Z = (50 - py) * S,  Y = 좌우(카메라 쪽 -Y)

  python3 prawn_real.py [--quick] [--view side|hero|head|top|all] [--bg white|dark]
"""
import bpy
import bmesh
import json
import math
import os
import sys
import numpy as np
from mathutils import Vector

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import build_prawn as H  # 공통 유틸(tube, catmull, 재질 헬퍼 …)

argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else sys.argv[1:]
QUICK = "--quick" in argv
APPENDAGES = argv[argv.index("--app") + 1] if "--app" in argv else "traced"
VIEW = argv[argv.index("--view") + 1] if "--view" in argv else "all"
BG = argv[argv.index("--bg") + 1] if "--bg" in argv else "both"
rng = np.random.default_rng(11)
smooth = H.smoothstep

S = 0.04  # cm / px
HEIGHT_IMG = None
PHOTO_IMG = None
MASK_IMG = None
PROJECT = True
DORSAL_OFF = float(os.environ.get('DORSAL_OFF', 0.6))


def W(px, py, y=0.0):
    return np.array([(px - 300) * S, y, (50 - py) * S])


# ---------------------------------------------------------------------------
# 사진에서 읽은 형태
# ---------------------------------------------------------------------------
prof = json.load(open(os.path.join(HERE, "reference", "side_profile.json")))
_px = np.array([c[0] for c in prof], float)
_top = np.array([c[2] for c in prof], float)       # 다리를 지운(opened) 마스크의 등선
_top_s = np.convolve(np.pad(_top, 4, mode="edge"), np.ones(9) / 9, mode="valid")

CARA_X = (92.0, 244.0)                                # 갑각 앞끝 ~ 뒤끝
SEG_X = [240.0, 285.0, 327.0, 368.0, 408.0, 446.0, 496.0]  # 배마디 1~6 경계
TELSON_X = (490.0, 592.0)

# 갑각 등선(이마뿔 능선 제외) — 앞쪽은 사진에서 직접 읽음
_cd_x = [92, 105, 120, 140, 160, 180, 200, 220, 240, 246]
_cd_y = [33, 29, 26.5, 25, 25.5, 28, 32.5, 37.5, 41.5, 42]
# 배선: 갑각 아래 가장자리 → 옆판(pleura) 가장자리
_v_x = [92, 100, 115, 135, 155, 175, 195, 215, 233, 244, 250, 265, 285, 305, 327, 347, 368, 388, 408,
        427, 446, 470, 496]
_v_y = [42, 50, 61, 71, 78, 83, 87, 90, 92, 94, 103, 106, 106, 106.5, 105, 103, 100, 97, 93,
        88, 83, 76, 70]


def dorsal_y(px):
    if px <= 246:
        return float(np.interp(px, _cd_x, _cd_y))
    return float(np.interp(px, _px, _top_s)) + DORSAL_OFF


_bot = np.array([c[3] for c in prof], float)
# 배마디 구간: 사진의 (다리 지운) 아랫선을 따라가되, 헤엄다리 밑동 몫만큼 약간 위로
_ab_x = np.arange(250, 497)
_ab_raw = np.interp(_ab_x, _px, _bot)
_ab_med = np.array([np.median(_ab_raw[max(0, i - 6):i + 7]) for i in range(len(_ab_raw))])
_ab_y = np.minimum(_ab_med - 4.0, 125)


def ventral_y(px):
    if px < 250:
        return float(np.interp(px, _v_x, _v_y))
    return float(np.interp(px, _ab_x, _ab_y))


def width_ratio(px):
    # 반폭 / 반높이 : 갑각은 좀 넓고 꼬리로 갈수록 납작
    return float(np.interp(px, [92, 130, 240, 300, 446, 496], [0.42, 0.66, 0.66, 0.60, 0.52, 0.55]))


def body_frame(px):
    """px 위치에서 몸 중심, 반높이, 반폭 (월드 cm)."""
    t, b = dorsal_y(px), ventral_y(px)
    c = W(px, (t + b) / 2)
    hh = (b - t) / 2 * S
    return c, hh, hh * width_ratio(px)


# ---------------------------------------------------------------------------
# 단면
# ---------------------------------------------------------------------------
def section(a, b, phi, angular=0.0, keel=0.0, stern=0.62, lobe=1.0):
    """b: 중심~옆판 가장자리 반높이, a: 반폭.
    아래쪽은 옆판이 바깥에서 내려오고 안쪽은 배 밑판(stern)으로 올라간다."""
    c, s = math.cos(phi), math.sin(phi)
    if s >= 0:
        e = 2.2 - 0.8 * angular
        x = a * math.copysign(abs(c) ** (2 / e), c)
        y = b * abs(s) ** (2 / e)
        y += keel * math.exp(-(c / 0.09) ** 2)
        ridge = angular * 0.08 * math.exp(-((abs(c) - 0.5) / 0.07) ** 2)
        x += math.copysign(ridge * a, c)
        y += ridge * b * 0.5
        return x, y
    q = abs(s)
    sg = 1.0 if c >= 0 else -1.0
    edge = 0.74
    low = 1.0 - 0.18 * (1 - lobe)
    if q <= edge:
        r = q / edge
        x = a * (1 - 0.15 * r * r)
        y = -b * low * math.sin(0.5 * math.pi * r) ** 0.85
    else:
        r = (q - edge) / (1 - edge)
        r2 = r * r * (3 - 2 * r)
        x = a * 0.85 * (1 - r) ** 0.8
        y = -b * (low - (low - stern) * r2)
    return sg * x, y


SEAM = -math.pi / 2
U0, U1 = 0.0, 600.0


def u_of(px):
    return (px - U0) / (U1 - U0)


def shell(name, x0, x1, mat, root, n=60, ring=64, tuck=0.97, flare=1.012, angular_fn=None,
          keel_fn=None, lobe=True, cap_start=False, thick=0.012):
    xs = np.linspace(x0, x1, n)
    data = [body_frame(x) for x in xs]
    pts = np.array([d[0] for d in data])
    T, N, B = H.frames(pts, (0, 0, 1))

    def sec(i, s, phi):
        sc = tuck + (1 - tuck) * smooth(0.0, 0.25, s)
        sc *= 1 + (flare - 1) * smooth(0.8, 1.0, s)
        _, hh, hw = data[i]
        lb = math.sin(math.pi * min(1.0, max(0.0, (s - 0.03) / 0.94))) ** 0.5 if lobe else 1.0
        ang = angular_fn(xs[i]) if angular_fn else 0.0
        kl = keel_fn(xs[i]) if keel_fn else 0.0
        return section(hw * sc, hh * sc, phi, ang, kl, lobe=lb)

    ob = H.tube(name, pts, sec, ring=ring, u_range=(u_of(x0), u_of(x1)), cap_start=cap_start,
                cap_end=False, mat=mat, parent=root, frames_override=(T, N, B), phase=SEAM)
    sol = ob.modifiers.new("Shell", "SOLIDIFY")
    sol.thickness = thick
    sol.offset = -1
    sub = ob.modifiers.new("Smooth", "SUBSURF")
    sub.levels = 1
    sub.render_levels = 2
    return ob


# ---------------------------------------------------------------------------
# 텍스처 — 사진 2의 줄무늬 배치를 따름
# ---------------------------------------------------------------------------
def fbm2(h, w, cells, octaves=4, seed=0):
    r = np.random.default_rng(seed)
    out = np.zeros((h, w))
    amp, tot = 1.0, 0.0
    for o in range(octaves):
        ch, cw = cells[0] * 2 ** o + 1, cells[1] * 2 ** o + 1
        g = r.standard_normal((ch, cw))
        yi = np.linspace(0, ch - 1, h)
        xi = np.linspace(0, cw - 1, w)
        y0 = np.floor(yi).astype(int).clip(0, ch - 2)
        x0 = np.floor(xi).astype(int).clip(0, cw - 2)
        fy = (yi - y0)[:, None]
        fx = (xi - x0)[None, :]
        fy = fy * fy * (3 - 2 * fy)
        fx = fx * fx * (3 - 2 * fx)
        a = g[y0][:, x0]
        b = g[y0][:, x0 + 1]
        c = g[y0 + 1][:, x0]
        d = g[y0 + 1][:, x0 + 1]
        out += amp * (a * (1 - fx) * (1 - fy) + b * fx * (1 - fy) + c * (1 - fx) * fy + d * fx * fy)
        tot += amp
        amp *= 0.5
    return out / tot


def make_texture(Wt, Ht):
    u = (np.arange(Wt) + 0.5) / Wt
    v = (np.arange(Ht) + 0.5) / Ht
    Ug, Vg = np.meshgrid(u, v)
    px = U0 + Ug * (U1 - U0)
    phi = Vg * 2 * np.pi + SEAM
    zl = np.sin(phi)
    # 등(0)에서 옆판 가장자리(1)까지 깊이
    depth = np.clip((1 - zl) / 1.75, 0, 1)
    # 텍스처를 주기적으로 만들기 위해 v 대칭 노이즈
    vv = np.abs(Vg - 0.5 - SEAM / (2 * np.pi)) % 1.0
    n1 = fbm2(Ht, Wt, (6, 60), 4, 1)
    n2 = fbm2(Ht, Wt, (12, 160), 3, 2)
    n_sym = (n1 + np.flipud(n1)) * 0.5
    n_e = (n2 + np.flipud(n2)) * 0.5

    def band(dist, half, soft):
        return 1 - smooth(half - soft, half + soft, np.abs(dist))

    st = np.zeros_like(px)
    # 갑각: 등 앞쪽에서 뒤아래로 비스듬한 띠 3줄 + 이마뿔 밑 짙은 부분
    on_c = (px > 90) & (px < 248)
    # (시작px, 끝px, 시작깊이, 끝깊이, 반폭) — 사진에서 읽은 갑각 띠
    for xa, xb, da, db, hw in [(104, 236, 0.30, 0.20, 0.10), (118, 240, 0.52, 0.50, 0.09)]:
        f = np.clip((px - xa) / (xb - xa), 0, 1)
        dc = da + (db - da) * f + 0.02 * n_e
        fade = smooth(xa - 4, xa + 10, px) * (1 - smooth(xb - 6, xb + 2, px))
        st = np.maximum(st, band(depth - dc, hw, 0.025) * fade * on_c)
    st = np.maximum(st, 0.7 * band(px - (234 - 3 * depth), 2.0, 1.2) * smooth(0.15, 0.3, depth) * (depth < 0.92))
    # 배마디: 앞-가운데 굵은 띠(아래로 갈수록 앞으로 기울고 가늘어짐) + 뒤쪽 가는 띠
    for i in range(6):
        x0, x1 = SEG_X[i], SEG_X[i + 1]
        L = x1 - x0
        on = (px > x0 - 3) & (px < x1 + 2)
        taper = 1 - 0.15 * depth
        c1 = x0 + 0.42 * L - 0.10 * L * depth + 3.5 * n_e
        st = np.maximum(st, band(px - c1, 0.15 * L * taper, 1.6) * on * (depth < 0.985))
        c2 = x0 + 0.86 * L - 0.05 * L * depth + 1.0 * n_e
        st = np.maximum(st, 0.85 * band(px - c2, 0.05 * L * taper + 0.6, 0.9) * on * (depth < 0.9))
    # 6번째 마디 뒤 끝과 꼬리마디
    st = np.maximum(st, 0.8 * band(px - 488, 4, 2) * (depth < 0.8))
    st = np.maximum(st, 0.9 * smooth(560, 585, px))
    st = np.clip(st * (0.80 + 0.35 * n_sym), 0, 1)

    # 색
    base_d = np.array([0.70, 0.66, 0.58])   # 등: 회백색 크림
    base_s = np.array([0.70, 0.72, 0.68])   # 옆
    base_v = np.array([0.66, 0.72, 0.78])   # 배쪽: 푸르스름
    wv = smooth(0.55, 0.95, depth)[..., None]
    wd = smooth(0.35, 0.0, depth)[..., None]
    base = base_s * (1 - wv - wd) + base_v * wv + base_d * wd
    base *= (0.95 + 0.07 * n_sym)[..., None]
    base *= (1 - 0.12 * np.exp(-((depth - 0.45) / 0.2) ** 2))[..., None]
    red = np.array([0.62, 0.17, 0.05])
    dark = np.array([0.36, 0.07, 0.03])
    blue = np.array([0.22, 0.25, 0.42])
    core = smooth(0.55, 1.0, st)[..., None]
    scol = red * (1 - core) + dark * core
    scol = scol * (1 - 0.45 * wv) + blue * 0.45 * wv
    s = st[..., None]
    col = base * (1 - s) + scol * s
    # 색소포 점
    sp = (rng.random(px.shape) > 0.993) * smooth(0.95, 0.2, depth)
    col *= (1 - 0.35 * sp)[..., None]
    # 마디 앞 겹침부는 살짝 진하게
    for x in SEG_X:
        col *= (1 - 0.12 * band(px - x - 2, 2.5, 1.5))[..., None]
    col = col * (1 - 0.5 * smooth(0.9, 0.98, depth)[..., None]) + 0.5 * smooth(0.9, 0.98, depth)[..., None] * np.array([0.9, 0.9, 0.88])
    col = np.clip(col, 0, 1)

    # 높이 맵: 갑각 홈(목홈·간홈), 옆 능선, 마디 경첩선, 옆판 가장자리 테
    hgt = np.zeros_like(px)
    on_c = (px > 95) & (px < 240)
    for xa, xb, da, db in [(150, 175, 0.05, 0.55), (120, 190, 0.45, 0.62), (100, 140, 0.30, 0.40)]:
        f = np.clip((px - xa) / (xb - xa), 0, 1)
        dc = da + (db - da) * f
        fade = smooth(xa - 3, xa + 5, px) * (1 - smooth(xb - 5, xb + 3, px))
        hgt -= 0.8 * band(depth - dc, 0.012, 0.012) * fade * on_c
    hgt += 0.5 * band(depth - 0.40, 0.01, 0.015) * on_c * smooth(110, 130, px) * (1 - smooth(200, 225, px))
    for x in SEG_X[1:]:
        hgt -= 0.6 * band(px - (x - 9), 0.8, 0.8) * (depth < 0.85)
    hgt += 0.6 * band(depth - 0.93, 0.015, 0.02) * (px > 244)
    hgt += 0.15 * n2
    himg = bpy.data.images.new("PrawnHeight", Wt, Ht, alpha=False, float_buffer=True)
    himg.colorspace_settings.name = "Non-Color"
    hrgba = np.repeat(((hgt - hgt.min()) / (np.ptp(hgt) + 1e-6))[..., None], 3, 2)
    himg.pixels.foreach_set(np.concatenate([hrgba, np.ones((Ht, Wt, 1))], 2).astype(np.float32).ravel())
    himg.update()
    himg.pack()
    global HEIGHT_IMG
    HEIGHT_IMG = himg

    img = bpy.data.images.new("PrawnTex", Wt, Ht, alpha=False)
    img.colorspace_settings.name = "sRGB"
    rgba = np.concatenate([col, np.ones((Ht, Wt, 1))], 2).astype(np.float32)
    img.pixels.foreach_set(rgba.ravel())
    img.update()
    img.filepath_raw = os.path.join(HERE, "prawn_real_texture.png")
    img.file_format = "PNG"
    img.save()
    img.pack()
    return img


# ---------------------------------------------------------------------------
# 재질
# ---------------------------------------------------------------------------
def wet_shell(bsdf, sss=0.45, scale=0.2, rough=0.32):
    H.set_in(bsdf, "Roughness", rough)
    H.set_in(bsdf, "Subsurface Weight", sss)
    H.set_in(bsdf, "Subsurface Radius", (0.9, 0.8, 0.7))
    H.set_in(bsdf, "Subsurface Scale", scale)
    H.set_in(bsdf, "Subsurface Anisotropy", 0.3)
    H.set_in(bsdf, "Coat Weight", 1.0)
    H.set_in(bsdf, "Coat Roughness", 0.035)
    H.set_in(bsdf, "Coat IOR", 1.4)
    H.set_in(bsdf, "Specular IOR Level", 0.5)


def photo_projection(nt, bsdf, fallback_socket):
    """사진 2를 옆(Y축 방향)으로 투영해 Base Color 에 연결. 사진 마스크 밖은 fallback 색."""
    geo = nt.nodes.new("ShaderNodeNewGeometry")
    sep = nt.nodes.new("ShaderNodeSeparateXYZ")
    nt.links.new(geo.outputs["Position"], sep.inputs[0])
    # u = (X/S + 300)/600,  v = 1 - (50 - Z/S)/209
    mu = nt.nodes.new("ShaderNodeMath"); mu.operation = "MULTIPLY_ADD"
    mu.inputs[1].default_value = 1.0 / (S * 600); mu.inputs[2].default_value = 0.5
    nt.links.new(sep.outputs[0], mu.inputs[0])
    mv = nt.nodes.new("ShaderNodeMath"); mv.operation = "MULTIPLY_ADD"
    mv.inputs[1].default_value = 1.0 / (S * 209); mv.inputs[2].default_value = 1 - 50 / 209
    nt.links.new(sep.outputs[2], mv.inputs[0])
    comb = nt.nodes.new("ShaderNodeCombineXYZ")
    nt.links.new(mu.outputs[0], comb.inputs[0])
    nt.links.new(mv.outputs[0], comb.inputs[1])
    ph = nt.nodes.new("ShaderNodeTexImage")
    ph.image = PHOTO_IMG
    ph.extension = "EXTEND"
    ph.interpolation = "Linear"
    mk = nt.nodes.new("ShaderNodeTexImage")
    mk.image = MASK_IMG
    mk.extension = "EXTEND"
    nt.links.new(comb.outputs[0], ph.inputs[0])
    nt.links.new(comb.outputs[0], mk.inputs[0])
    mix = nt.nodes.new("ShaderNodeMix"); mix.data_type = "RGBA"
    nt.links.new(mk.outputs[0], mix.inputs["Factor"])
    nt.links.new(fallback_socket, mix.inputs["A"])
    nt.links.new(ph.outputs[0], mix.inputs["B"])
    nt.links.new(mix.outputs["Result"], bsdf.inputs["Base Color"])


def load_photo_images():
    global PHOTO_IMG, MASK_IMG
    # 사진의 흰 배경 픽셀을 가장 가까운 새우 픽셀 색으로 채운 '확장 사진'
    # → 모델 가장자리가 1~2px 어긋나도 흰색이 묻지 않음
    from PIL import Image as _I, ImageFilter as _F
    from scipy import ndimage as _nd
    ph = np.asarray(_I.open(os.path.join(HERE, "reference", "side_photo.png")).convert("RGB"))
    mk = np.asarray(_I.open(os.path.join(HERE, "reference", "side_mask.png")).convert("L")) > 127
    core = np.asarray(_I.fromarray((mk * 255).astype(np.uint8)).filter(_F.MinFilter(3))) > 127
    _, (iy, ix) = _nd.distance_transform_edt(~core, return_indices=True)
    ext = ph[iy, ix]
    ext[core] = ph[core]
    path_e = os.path.join(HERE, "reference", "_photo_ext.png")
    _I.fromarray(ext).save(path_e)
    PHOTO_IMG = bpy.data.images.load(path_e)
    PHOTO_IMG.pack()
    path = os.path.join(HERE, "reference", "_mask_full.png")
    _I.fromarray(np.full(mk.shape, 255, np.uint8)).save(path)
    MASK_IMG = bpy.data.images.load(path)
    MASK_IMG.colorspace_settings.name = "Non-Color"
    MASK_IMG.pack()


def mat_body(img):
    m = bpy.data.materials.new("Shell")
    nt, bsdf = H.principled(m)
    uv = nt.nodes.new("ShaderNodeUVMap")
    tx = nt.nodes.new("ShaderNodeTexImage")
    tx.image = img
    tx.interpolation = "Cubic"
    nt.links.new(uv.outputs[0], tx.inputs[0])
    nt.links.new(tx.outputs[0], bsdf.inputs["Base Color"])
    if PROJECT:
        photo_projection(nt, bsdf, tx.outputs[0])
    wet_shell(bsdf, sss=0.25, scale=0.15)
    H.set_in(bsdf, "Coat Weight", 0.8)
    # 표면: 미세한 오돌토돌 + 큰 굴곡
    n1 = nt.nodes.new("ShaderNodeTexNoise")
    n1.inputs["Scale"].default_value = 140
    n1.inputs["Detail"].default_value = 8
    n2 = nt.nodes.new("ShaderNodeTexNoise")
    n2.inputs["Scale"].default_value = 9
    mix = nt.nodes.new("ShaderNodeMath")
    mix.operation = "MULTIPLY_ADD"
    mix.inputs[1].default_value = 0.35
    nt.links.new(n2.outputs["Fac"], mix.inputs[0])
    nt.links.new(n1.outputs["Fac"], mix.inputs[2])
    htx = nt.nodes.new("ShaderNodeTexImage")
    htx.image = HEIGHT_IMG
    htx.interpolation = "Cubic"
    nt.links.new(uv.outputs[0], htx.inputs[0])
    add = nt.nodes.new("ShaderNodeMath")
    add.operation = "MULTIPLY_ADD"
    add.inputs[1].default_value = 6.0
    nt.links.new(htx.outputs[0], add.inputs[0])
    nt.links.new(mix.outputs[0], add.inputs[2])
    bump = nt.nodes.new("ShaderNodeBump")
    bump.inputs["Strength"].default_value = 0.25
    bump.inputs["Distance"].default_value = 0.01
    nt.links.new(add.outputs[0], bump.inputs["Height"])
    nt.links.new(bump.outputs["Normal"], bsdf.inputs["Normal"])
    nt.links.new(bump.outputs["Normal"], bsdf.inputs["Coat Normal"])
    return m


def mat_grad(name, stops, sss=0.8, rough=0.35, coat=0.8, transmission=0.0, axis=0, project=False):
    m = bpy.data.materials.new(name)
    nt, bsdf = H.principled(m)
    uv = nt.nodes.new("ShaderNodeUVMap")
    sep = nt.nodes.new("ShaderNodeSeparateXYZ")
    ramp = nt.nodes.new("ShaderNodeValToRGB")
    nt.links.new(uv.outputs[0], sep.inputs[0])
    nt.links.new(sep.outputs[axis], ramp.inputs[0])
    cr = ramp.color_ramp
    cr.interpolation = "EASE"
    cr.elements[0].position = stops[0][0]
    cr.elements[0].color = (*stops[0][1], 1)
    cr.elements[1].position = stops[-1][0]
    cr.elements[1].color = (*stops[-1][1], 1)
    for p, c in stops[1:-1]:
        e = cr.elements.new(p)
        e.color = (*c, 1)
    nt.links.new(ramp.outputs[0], bsdf.inputs["Base Color"])
    if project and PROJECT:
        photo_projection(nt, bsdf, ramp.outputs[0])
    wet_shell(bsdf, sss=sss, scale=0.15, rough=rough)
    H.set_in(bsdf, "Coat Weight", coat)
    H.set_in(bsdf, "Transmission Weight", transmission)
    return m


def mat_eye():
    m = bpy.data.materials.new("Eye")
    nt, bsdf = H.principled(m)
    # 겹눈: 짙은 흑갈색 + 육각 낱눈 무늬(보로노이)
    vor = nt.nodes.new("ShaderNodeTexVoronoi")
    vor.inputs["Scale"].default_value = 90
    ramp = nt.nodes.new("ShaderNodeValToRGB")
    ramp.color_ramp.elements[0].color = (0.02, 0.018, 0.016, 1)
    ramp.color_ramp.elements[1].position = 0.9
    ramp.color_ramp.elements[1].color = (0.22, 0.14, 0.05, 1)
    nt.links.new(vor.outputs["Distance"], ramp.inputs[0])
    nt.links.new(ramp.outputs[0], bsdf.inputs["Base Color"])
    if PROJECT:
        photo_projection(nt, bsdf, ramp.outputs[0])
    H.set_in(bsdf, "Roughness", 0.3)
    H.set_in(bsdf, "Coat Weight", 1.0)
    H.set_in(bsdf, "Coat Roughness", 0.02)
    H.set_in(bsdf, "Sheen Weight", 0.5)
    H.set_in(bsdf, "Sheen Tint", (0.5, 0.45, 0.25, 1))
    bump = nt.nodes.new("ShaderNodeBump")
    bump.inputs["Strength"].default_value = 0.25
    nt.links.new(vor.outputs["Distance"], bump.inputs["Height"])
    nt.links.new(bump.outputs["Normal"], bsdf.inputs["Normal"])
    return m


# ---------------------------------------------------------------------------
# 이마뿔: 사진의 윗선/아랫선을 그대로
# ---------------------------------------------------------------------------
def make_rostrum(root, mat):
    # (px, 윗선 y, 아랫선 y)  — 갑각 위 능선(뒤) → 끝(앞)
    prof_r = [
        (232, 40.0, 43.5), (210, 34.5, 38.5), (190, 30.5, 34.0), (170, 27.0, 31.0), (150, 24.0, 29.0),
        (135, 21.5, 28.0), (120, 18.5, 28.5), (108, 16.0, 29.0), (96, 14.0, 28.5), (84, 12.5, 26.5),
        (72, 11.3, 24.0), (60, 10.6, 21.0), (50, 10.5, 18.0), (42, 11.0, 15.5), (36, 12.0, 13.5),
        (33, 12.6, 12.9),
    ]
    xs = np.linspace(232, 33, 900)
    top = np.interp(xs, [p[0] for p in prof_r][::-1], [p[1] for p in prof_r][::-1])
    bot = np.interp(xs, [p[0] for p in prof_r][::-1], [p[2] for p in prof_r][::-1])
    # 톱니: 위 가장자리 9개(갑각 위 2개 포함), 앞을 향함 / 아래 1개
    teeth_x = [178, 158, 128, 114, 101, 89, 78, 67, 57]
    tooth = np.zeros_like(xs)
    for i, tx in enumerate(teeth_x):
        w = 9.5 - 0.35 * i
        d = tx - xs                    # 톱니 끝(tx)에서 뒤쪽(+)으로 경사
        rise = np.clip(1 - (-d) / w, 0, 1) ** 1.4 * ((-d) >= -0.6) * ((-d) <= w)
        tooth = np.maximum(tooth, rise * (2.6 - 0.12 * i))
    top = top - tooth
    top = top + 1.6 * (1 - smooth(60, 80, xs))   # 끝쪽 윗선: 사진 실루엣에 맞춤
    d = xs - 52
    bot = bot + np.clip(1 - np.abs(d) / 4, 0, 1) * (d < 0.5) * 2.2
    # 갑각 위 부분은 몸 안으로 묻음
    sink = np.where(xs > 112, 3.5, 3.5 * smooth(90, 112, xs))
    bot = bot + sink

    bm = bmesh.new()
    s = (232 - xs) / (232 - 33)
    th_top = 0.004
    th_bot = 0.05 * (1 - 0.8 * s) + 0.006
    rows = []
    for sign in (1, -1):
        rt = [bm.verts.new(tuple(W(x, top[i], th_top * sign))) for i, x in enumerate(xs)]
        rmid = [bm.verts.new(tuple(W(x, top[i] * 0.55 + bot[i] * 0.45, th_bot[i] * 0.8 * sign)))
                for i, x in enumerate(xs)]
        rb = [bm.verts.new(tuple(W(x, bot[i], th_bot[i] * sign))) for i, x in enumerate(xs)]
        rows.append((rt, rmid, rb))
    (a0, m0, b0), (a1, m1, b1) = rows
    for i in range(len(xs) - 1):
        bm.faces.new([a0[i], a0[i + 1], m0[i + 1], m0[i]])
        bm.faces.new([m0[i], m0[i + 1], b0[i + 1], b0[i]])
        bm.faces.new([a1[i + 1], a1[i], m1[i], m1[i + 1]])
        bm.faces.new([m1[i + 1], m1[i], b1[i], b1[i + 1]])
        bm.faces.new([a0[i], a1[i], a1[i + 1], a0[i + 1]])
        bm.faces.new([b0[i + 1], b1[i + 1], b1[i], b0[i]])
    me = bpy.data.meshes.new("Rostrum")
    bm.to_mesh(me)
    bm.free()
    me.polygons.foreach_set("use_smooth", [True] * len(me.polygons))
    uvl = me.uv_layers.new(name="UVMap")
    uvs = []
    for poly in me.polygons:
        for li in poly.loop_indices:
            co = me.vertices[me.loops[li].vertex_index].co
            pxv = co.x / S + 300
            uvs.append(((232 - pxv) / (232 - 33), 0.5))
    uvl.data.foreach_set("uv", np.array(uvs, np.float32).ravel())
    ob = bpy.data.objects.new("Rostrum", me)
    bpy.context.collection.objects.link(ob)
    me.materials.append(mat)
    ob.parent = root
    return ob


# ---------------------------------------------------------------------------
# 부속지
# ---------------------------------------------------------------------------
def polyline(ctrl, n, round_r=0.06):
    """관절에서 살짝만 둥글게 꺾이는 직선 마디 체인."""
    P = np.asarray(ctrl, float)
    L = H.arclen(P)
    ss = np.linspace(0, L[-1], n)
    out = np.array([[np.interp(x, L, P[:, k]) for k in range(3)] for x in ss])
    k = max(1, int(round_r / (L[-1] / n)))
    sm = out.copy()
    for i in range(1, n - 1):
        a, b = max(0, i - k), min(n, i + k + 1)
        sm[i] = out[a:b].mean(0)
    sm[0], sm[-1] = out[0], out[-1]
    return sm


def limb(name, ctrl, r0, r1, mat, root, n=50, ring=10, flat=1.0, up=(0, 0, 1), joints=(), bulge=0.12,
         linear=False):
    pts = polyline(ctrl, n) if linear else H.catmull(ctrl, n)
    L = H.arclen(np.array(ctrl, float))
    jt = [l / L[-1] for l in L[1:-1]] if joints == "ctrl" else list(joints)

    def sec(i, s, phi):
        r = r0 + (r1 - r0) * s
        for j in jt:
            r *= 1 + bulge * math.exp(-((s - j) / 0.018) ** 2)
            r *= 1 - 0.10 * math.exp(-((s - j - 0.03) / 0.015) ** 2)
        return math.cos(phi) * r, math.sin(phi) * r * flat
    return H.tube(name, pts, sec, up_hint=up, ring=ring, mat=mat, parent=root)


class Setae:
    """잔털을 한 메시에 모아 만든다(얇은 삼각기둥)."""

    def __init__(self):
        self.v, self.f = [], []

    def add(self, p0, d, length, r=0.006):
        d = np.asarray(d, float)
        d /= np.linalg.norm(d)
        a = np.cross(d, [0, 0, 1.0])
        if np.linalg.norm(a) < 1e-4:
            a = np.cross(d, [0, 1.0, 0])
        a /= np.linalg.norm(a)
        b = np.cross(d, a)
        i0 = len(self.v)
        for k in range(3):
            ang = 2 * math.pi * k / 3
            off = (a * math.cos(ang) + b * math.sin(ang)) * r
            self.v.append(np.asarray(p0) + off)
        self.v.append(np.asarray(p0) + d * length)
        for k in range(3):
            self.f.append((i0 + k, i0 + (k + 1) % 3, i0 + 3))

    def build(self, name, mat, root):
        if not self.v:
            return None
        return H.build_mesh(name, self.v, self.f, None, smooth=True, mat=mat, parent=root)


def blade(name, pts, width_fn, wdir_hint, thick, mat, root, setae=None, seta_len=0.18, seta_side=(1, -1),
          seta_from=0.25, ring=20):
    """납작한 판 + 가장자리 잔털."""
    ob = H.flat_blade(name, lambda s: width_fn(s), pts, up_hint=tuple(wdir_hint), thickness=thick,
                      ring=ring, mat=mat, parent=root)
    if setae is not None:
        T, N, B = H.frames(np.asarray(pts), wdir_hint)
        Ls = H.arclen(np.asarray(pts))
        Ls = Ls / Ls[-1]
        for i in range(0, len(pts), 1):
            s = Ls[i]
            if s < seta_from:
                continue
            w = width_fn(s)
            for sd in seta_side:
                for k in range(1):
                    if rng.random() < 0.35:
                        continue
                    p0 = pts[i] + N[i] * w * sd * 0.96
                    dirv = N[i] * sd * 0.75 + T[i] * 0.65 + rng.normal(0, 0.12, 3)
                    setae.add(p0, dirv, seta_len * (0.7 + 0.5 * rng.random()) * (0.6 + 0.4 * s))
        # 끝부분
        for k in range(10):
            setae.add(pts[-1], T[-1] + N[-1] * rng.normal(0, 0.6) + rng.normal(0, 0.1, 3), seta_len * 0.8)
    return ob


def make_eyes(root, eye_mat, stalk_mat):
    for side in (1, -1):
        y = -side * 0.34
        base = W(96, 30, -side * 0.18)
        tip = W(84, 27.5, y)
        limb(f"EyeStalk_{side}", [base, (base + tip) / 2, tip], 0.15, 0.17, stalk_mat, root, n=12, ring=14)
        bpy.ops.mesh.primitive_uv_sphere_add(segments=48, ring_count=32, radius=0.24,
                                             location=tuple(W(78.5, 27, y - side * 0.06)))
        eye = bpy.context.active_object
        eye.name = f"Eye_{side}"
        eye.scale = (1.15, 1.0, 1.05)
        eye.data.materials.append(eye_mat)
        bpy.ops.object.shade_smooth()
        eye.parent = root


def make_front(root, m_ant, m_scale, m_ped, setae):
    for side in (1, -1):
        y = -side
        # 더듬이비늘(scaphocerite): 길쭉하고 끝이 뾰족한 판, 안쪽 가장자리에 잔털
        p = [W(100, 40, y * 0.40), W(75, 37, y * 0.48), W(45, 32.5, y * 0.50), W(18, 29.5, y * 0.46)]
        pts = H.catmull(p, 60)
        wfn = lambda s: 0.06 + 0.17 * math.sin(math.pi * min(1, 0.1 + s * 0.95)) ** 0.7 * (1 - 0.4 * s)
        blade(f"AntennalScale_{side}", pts, wfn, (0, y * 0.3, 1.0), 0.022, m_scale, root, setae,
              seta_len=0.10, seta_side=(-1,), seta_from=0.2)
        # 제1더듬이: 자루 + 두 가닥
        ped = [W(96, 34, y * 0.14), W(75, 33, y * 0.16), W(52, 31.5, y * 0.18), W(36, 30.5, y * 0.2)]
        limb(f"AntennulePed_{side}", ped, 0.085, 0.05, m_ped, root, n=30, ring=10, joints="ctrl")
        tip = ped[-1]
        for k, (dz, ln) in enumerate([(-0.15, 2.4), (-0.45, 2.0)]):
            c = [tip, tip + np.array([-0.6, y * 0.05, dz * 0.4]), tip + np.array([-ln * 0.65, y * 0.12, dz]),
                 tip + np.array([-ln, y * 0.18, dz * 1.3 - 0.15])]
            limb(f"AntennuleFl_{side}_{k}", c, 0.03, 0.006, m_ant, root, n=50, ring=6)
        # 제2더듬이: 자루 → 몸보다 긴 채찍, 몸 아래로 휘어 뒤로
        b0 = W(98, 42, y * 0.30)
        pd = [b0, W(86, 42.5, y * 0.36), W(72, 42, y * 0.38)]
        limb(f"AntennaPed_{side}", pd, 0.10, 0.07, m_ped, root, n=16, ring=10, joints="ctrl")
        off = 0.0 if side == 1 else 0.35
        ctrl = [pd[-1], W(55, 44, y * 0.42), W(30, 52 + off * 5, y * 0.45), W(18, 75, y * 0.5),
                W(40, 110 + off * 8, y * 0.55), W(120, 150 + off * 10, y * 0.6), W(260, 178 + off * 8, y * 0.6),
                W(420, 186 + off * 6, y * 0.6), W(560, 176, y * 0.6), W(660, 150 - off * 6, y * 0.6)]
        limb(f"Antenna_{side}", ctrl, 0.055, 0.007, m_ant, root, n=500, ring=8)


def leg_chain(base, segs, side, spread):
    """segs: [(길이cm, 각도deg)] 옆모습 평면에서 관절 체인. 각도 0 = 앞(-X), 90 = 아래."""
    pts = [np.array(base)]
    y = base[1]
    for i, (ln, ang) in enumerate(segs):
        a = math.radians(ang)
        y += -side * spread[i]
        p = pts[-1] + np.array([-math.cos(a) * ln, 0, -math.sin(a) * ln])
        p[1] = y
        pts.append(p)
    return pts


def make_legs(root, m_leg, m_claw, m_mxp):
    # 제3턱다리: 앞으로 길게
    for side in (1, -1):
        base = W(112, 56, -side * 0.18)
        c = leg_chain(base, [(0.5, 70), (0.9, 35), (0.9, 15), (0.8, 10), (0.6, 25)], side,
                      [0.05, 0.08, 0.05, 0.02, 0.0])
        limb(f"Maxilliped3_{side}", c, 0.06, 0.018, m_mxp, root, n=60, ring=10, joints="ctrl", linear=True)
    # 걷는다리 5쌍 (사진 2: 갑각 밑에서 앞아래로)
    specs = [
        # px, 마디들 [(길이cm, 각도deg)] — 각도 0=앞, 90=아래.  사진 2처럼 앞아래로 모여 뻗음
        (128, [(0.30, 100), (0.55, 60), (1.10, 35), (0.65, 70), (0.55, 55)], True),
        (148, [(0.30, 100), (0.65, 62), (1.30, 40), (0.75, 72), (0.60, 58)], True),
        (168, [(0.30, 100), (0.75, 64), (1.50, 45), (0.85, 76), (0.65, 62)], True),
        (190, [(0.30, 100), (0.80, 68), (1.60, 50), (0.90, 82), (0.60, 70)], False),
        (212, [(0.30, 100), (0.85, 72), (1.65, 55), (0.95, 88), (0.60, 78)], False),
    ]
    for li, (px, segs, chela) in enumerate(specs):
        for side in (1, -1):
            yb = ventral_y(px) - 14 - li * 1.0
            base = W(px, yb, -side * 0.16)
            j = [(l * 0.85 * (1 + 0.07 * rng.standard_normal()), a + 11 * rng.standard_normal()) for l, a in segs]
            c = leg_chain(base, j, side, [0.06, 0.07, 0.05 + 0.04 * rng.random(), 0.04 * rng.standard_normal(), 0.02])
            limb(f"Pereiopod{li + 1}_{side}", c, 0.085, 0.026, m_leg, root, n=90, ring=10, joints="ctrl",
                 linear=True)
            if chela:
                tip = c[-1]
                d = tip - c[-2]
                d /= np.linalg.norm(d)
                pp = np.cross(d, [0, 1.0, 0])
                for k, sg in enumerate((1, -1)):
                    cc = [tip - d * 0.05, tip + d * 0.12 + pp * 0.035 * sg, tip + d * 0.26 + pp * 0.01 * sg]
                    limb(f"Chela{li + 1}_{side}_{k}", cc, 0.028, 0.006, m_claw, root, n=12, ring=8)


def make_pleopods(root, m, setae):
    for i in range(5):
        x0, x1 = SEG_X[i], SEG_X[i + 1]
        px = x0 + 0.45 * (x1 - x0)
        c, hh, hw = body_frame(px)
        for side in (1, -1):
            base = c + np.array([0, -side * 0.10, -hh * 0.55])
            L = 0.95 - 0.08 * i
            fwd = np.array([-1.0, 0, 0])
            down = np.array([0, 0, -1.0])
            pe = base + down * L * 0.75 + fwd * L * 0.35 + np.array([0, -side * 0.06, 0])
            limb(f"PleopodPed{i + 1}_{side}", [base, base + down * 0.25 + fwd * 0.05, pe], 0.09, 0.06, m, root,
                 n=14, ring=10, flat=0.55, up=(1, 0, 0))
            for k, (ang, ln, wd) in enumerate([(32, 1.7, 0.075), (52, 1.45, 0.06)]):
                a = math.radians(ang)
                dvec = np.array([-math.cos(a), -side * 0.06 * (k + 1), -math.sin(a)])
                end = pe + dvec * ln * (1 - 0.07 * i)
                mid = (pe + end) / 2 + np.array([0.08, 0, -0.06])
                pts = H.catmull([pe, mid, end], 24)
                blade(f"PleopodRamus{i + 1}_{side}_{k}", pts,
                      lambda s, w=wd: w * math.sin(math.pi * min(1, 0.2 + 0.8 * s)) ** 0.5 + 0.01,
                      (1, 0, 0), 0.015, m, root, setae, seta_len=0.16, seta_from=0.15)


def make_tail(root, m_body, m_uro, setae):
    # 꼬리마디: 뾰족, 등 고랑, 끝 가시
    xs = np.linspace(TELSON_X[0], TELSON_X[1], 40)
    cy = np.interp(xs, [490, 530, 560, 592], [52, 60, 68, 77])
    hh = np.interp(xs, [490, 530, 570, 592], [9, 6.5, 3.5, 0.6]) * S
    pts = np.array([W(x, y) for x, y in zip(xs, cy)])
    T, N, B = H.frames(pts, (0, 0, 1))

    def tsec(i, s, phi):
        c, sn = math.cos(phi), math.sin(phi)
        a = hh[i] * 0.9
        y = hh[i] * sn - (0.25 * hh[i] * math.exp(-(c / 0.2) ** 2) if sn > 0 else 0)
        return a * c, y
    H.tube("Telson", pts, tsec, ring=28, u_range=(u_of(TELSON_X[0]), u_of(TELSON_X[1])), cap_start=False,
           cap_end=True, mat=m_body, parent=root, frames_override=(T, N, B), phase=SEAM)
    # 꼬리부채: 사진 윤곽(위·아래 끝선)을 채우도록 맞춘 4장 (앞쪽 2장 + 뒤쪽 2장)
    ext = json.load(open(os.path.join(HERE, "reference", "side_extents.json")))["tail"]
    xs_f = np.arange(497, 591, 1.0)
    tops = np.array([ext[str(int(x))][0] for x in xs_f], float)
    bots = np.array([ext[str(int(x))][1] for x in xs_f], float)
    tops = np.convolve(np.pad(tops, 3, mode="edge"), np.ones(7) / 7, mode="valid")
    bots = np.convolve(np.pad(bots, 3, mode="edge"), np.ones(7) / 7, mode="valid")
    for idx, (fc, side, yoff) in enumerate([(0.27, 1, 0.30), (0.73, 1, 0.42), (0.30, -1, 0.30), (0.70, -1, 0.42)]):
        h = bots - tops
        cz = tops + fc * h
        hw = 0.30 * h * S
        pts = np.array([W(x, z, -side * yoff * (0.3 + 0.7 * (x - 497) / 94)) for x, z in zip(xs_f, cz)])
        hw_s = np.concatenate([hw[:1] * 0.6, hw[1:]])
        Ls = H.arclen(pts) / H.arclen(pts)[-1]
        wfn = lambda s_, L=Ls, w=hw_s: float(np.interp(s_, L, w)) * (1 - 0.85 * smooth(0.93, 1.0, s_)) + 0.008
        blade(f"Uropod_{idx}", pts, wfn, (0, 0, 1), 0.03, m_uro, root, setae, seta_len=0.04, seta_from=0.6)


def make_traced(root):
    """사진 실루엣의 뼈대(skeleton)에서 추적한 부속지: 굵기·색 모두 사진 픽셀에서."""
    path = os.path.join(HERE, "reference", "appendages.json")
    if not os.path.exists(path):
        return
    data = json.load(open(path))
    m = bpy.data.materials.new("TracedAppendage")
    nt, bsdf = H.principled(m)
    attr = nt.nodes.new("ShaderNodeVertexColor")
    attr.layer_name = "Col"
    nt.links.new(attr.outputs[0], bsdf.inputs["Base Color"])
    if PROJECT:
        photo_projection(nt, bsdf, attr.outputs[0])
    wet_shell(bsdf, sss=0.3, scale=0.1, rough=0.35)
    H.set_in(bsdf, "Coat Weight", 0.6)
    for bi, br in enumerate(data):
        P_ = np.array(br["pts"], float)          # (px, py)
        if len(P_) < 3:
            continue
        rad = np.array(br["r"], float)
        cols = np.array(br["rgb"], float) / 255.0
        for side in (1, -1):
            yb = -side * (0.15 + 0.35 * br.get("depth", 0.5))
            pts = np.array([W(x, y, yb) for x, y in P_])
            n = len(pts)
            ring = 8

            def sec(i, s_, phi, R=rad):
                r = max(R[i] * S, 0.012)
                return math.cos(phi) * r, math.sin(phi) * r
            ob = H.tube(f"Traced_{bi}_{side}", pts, sec, up_hint=(0, 1, 0), ring=ring, mat=m, parent=root)
            me = ob.data
            ca = me.color_attributes.new("Col", "FLOAT_COLOR", "POINT")
            vc = np.zeros((len(me.vertices), 4), np.float32)
            vc[:, 3] = 1
            for i in range(n):
                c = cols[i] ** 2.2  # sRGB → linear
                vc[i * ring:(i + 1) * ring, :3] = c
            vc[n * ring:, :3] = (cols[0] ** 2.2, cols[-1] ** 2.2)[0] if False else cols[0] ** 2.2
            if len(vc) > n * ring + 1:
                vc[n * ring + 1:, :3] = cols[-1] ** 2.2
            ca.data.foreach_set("color", vc.ravel())


# ---------------------------------------------------------------------------
def build(appendages=None):
    appendages = appendages or APPENDAGES
    H.reset_scene()
    root = bpy.data.objects.new("KurumaPrawn", None)
    bpy.context.collection.objects.link(root)

    load_photo_images()
    tex = make_texture(2048 if QUICK else 4096, 512 if QUICK else 1024)
    m_body = mat_body(tex)
    m_rost = mat_grad("Rostrum", [(0.0, (0.40, 0.16, 0.10)), (0.3, (0.12, 0.05, 0.035)),
                                  (0.6, (0.06, 0.035, 0.03)), (0.85, (0.10, 0.05, 0.04)),
                                  (1.0, (0.40, 0.30, 0.26))], sss=0.0, coat=0.25, project=True)
    m_leg = mat_grad("Legs", [(0.0, (0.70, 0.60, 0.40)), (0.3, (0.80, 0.72, 0.30)),
                              (0.55, (0.62, 0.68, 0.36)), (0.75, (0.88, 0.70, 0.16)),
                              (1.0, (0.80, 0.55, 0.14))], sss=0.3, transmission=0.1)
    m_mxp = mat_grad("Maxilliped", [(0.0, (0.82, 0.70, 0.55)), (0.5, (0.90, 0.78, 0.45)),
                                    (1.0, (0.85, 0.55, 0.35))], sss=0.8)
    m_claw = mat_grad("Chela", [(0.0, (0.95, 0.78, 0.25)), (1.0, (0.90, 0.62, 0.18))], sss=0.6)
    m_pleo = mat_grad("Pleopod", [(0.0, (0.78, 0.62, 0.45)), (0.35, (0.92, 0.76, 0.25)),
                                  (0.75, (0.80, 0.82, 0.40)), (1.0, (0.62, 0.74, 0.82))], sss=0.8,
                      transmission=0.35)
    m_ant = mat_grad("Antenna", [(0.0, (0.62, 0.22, 0.14)), (0.25, (0.72, 0.32, 0.22)),
                                 (1.0, (0.82, 0.58, 0.48))], sss=0.6, coat=0.5)
    m_ped = mat_grad("Peduncle", [(0.0, (0.74, 0.70, 0.66)), (1.0, (0.68, 0.48, 0.40))], sss=0.8)
    m_scale = mat_grad("AntennalScale", [(0.0, (0.58, 0.60, 0.62)), (0.6, (0.50, 0.56, 0.64)),
                                         (1.0, (0.50, 0.40, 0.38))], sss=0.8, transmission=0.3)
    m_uro = mat_grad("Uropod", [(0.0, (0.60, 0.55, 0.50)), (0.22, (0.22, 0.12, 0.08)),
                                (0.42, (0.12, 0.07, 0.05)),
                                (0.50, (0.95, 0.80, 0.18)), (0.64, (0.98, 0.76, 0.12)),
                                (0.70, (0.12, 0.14, 0.42)), (0.82, (0.08, 0.06, 0.20)),
                                (0.90, (0.45, 0.07, 0.04)), (1.0, (0.30, 0.05, 0.03))], sss=0.4,
                       project=True)
    m_setae = mat_grad("Setae", [(0.0, (0.92, 0.88, 0.75)), (1.0, (0.92, 0.88, 0.75))], sss=0.3,
                       transmission=0.5, coat=0.0)
    m_eye = mat_eye()
    setae = Setae()

    # 몸
    shell("Carapace", CARA_X[0], CARA_X[1] + 4, m_body, root, n=110, tuck=1.0, flare=1.01,
          angular_fn=lambda x: float(np.interp(x, [92, 120, 200, 244], [0.4, 1.0, 0.8, 0.3])),
          keel_fn=lambda x: 0.10 * smooth(100, 130, x) * (1 - smooth(225, 244, x)),
          lobe=False, cap_start=True, thick=0.01)
    for i in range(6):
        x0 = SEG_X[i] - (10 if i == 0 else 5)
        x1 = SEG_X[i + 1] + 1
        shell(f"Abdomen_{i + 1}", x0, x1, m_body, root, n=50, tuck=0.995 if i == 0 else 0.97,
              keel_fn=(lambda x: 0.05) if i >= 3 else None)
    make_rostrum(root, m_rost)
    make_eyes(root, m_eye, m_ped)
    if appendages == "procedural":
        make_front(root, m_ant, m_scale, m_ped, setae)
        make_legs(root, m_leg, m_claw, m_mxp)
        make_pleopods(root, m_pleo, setae)
    elif appendages == "traced":
        make_traced(root)
    make_tail(root, m_body, m_uro, setae)
    setae.build("Setae", m_setae, root)
    return root


def setup_scene(bg):
    sc = bpy.context.scene
    sc.render.engine = "CYCLES"
    sc.cycles.device = "CPU"
    sc.cycles.samples = 64 if QUICK else 200
    sc.cycles.use_denoising = True
    sc.cycles.max_bounces = 12
    sc.cycles.transmission_bounces = 12
    sc.render.resolution_x = 1200 if QUICK else 2000
    sc.render.resolution_y = 600 if QUICK else 1000
    sc.view_settings.view_transform = "AgX"
    sc.view_settings.exposure = -0.6 if bg == "white" else -0.4
    sc.view_settings.look = "AgX - Punchy" if bg == "white" else "AgX - Medium High Contrast"
    w = bpy.data.worlds.get("World") or bpy.data.worlds.new("World")
    sc.world = w
    w.use_nodes = True
    bgn = w.node_tree.nodes.get("Background")
    for ob in [o for o in bpy.data.objects if o.type == "LIGHT"]:
        bpy.data.objects.remove(ob, do_unlink=True)
    c = (0, 0, -0.5)
    sc.render.film_transparent = bg in ("white", "match")
    if bg == "match":
        # 비교용: 조명 없이 표면 색(albedo)만 그대로 — 사진 픽셀과 직접 비교하기 위함
        sc.view_settings.view_transform = "Standard"
        sc.view_settings.look = "None"
        sc.view_settings.exposure = 0.0
        bgn.inputs[1].default_value = 0.0
        for m in bpy.data.materials:
            if not m.node_tree:
                continue
            nt = m.node_tree
            for b in [n for n in nt.nodes if n.type == "BSDF_PRINCIPLED"]:
                src = b.inputs["Base Color"].links[0].from_socket if b.inputs["Base Color"].links else None
                out = [n for n in nt.nodes if n.type == "OUTPUT_MATERIAL"][0]
                em = nt.nodes.new("ShaderNodeEmission")
                if src:
                    nt.links.new(src, em.inputs["Color"])
                else:
                    em.inputs["Color"].default_value = b.inputs["Base Color"].default_value
                nt.links.new(em.outputs[0], out.inputs["Surface"])
        return
    if bg == "white":
        bgn.inputs[0].default_value = (1, 1, 1, 1)
        bgn.inputs[1].default_value = 0.12
        H.area_light("Key", (-6, -20, 18), c, 4200, 16)
        H.area_light("Fill", (6, -22, -4), c, 1300, 25)
        H.area_light("Top", (0, 2, 24), c, 1500, 25)
        strip = H.area_light("Strip", (-2, -14, 10), c, 2500, 1)
        strip.data.shape = "RECTANGLE"
        strip.data.size, strip.data.size_y = 22, 1.2
    else:
        bgn.inputs[0].default_value = (0, 0, 0, 1)
        bgn.inputs[1].default_value = 0.0
        H.area_light("Key", (-8, -20, 20), c, 8000, 18, (1.0, 0.97, 0.92))
        H.area_light("Fill", (8, -24, -8), c, 1800, 24, (0.85, 0.9, 1.0))
        H.area_light("Rim", (10, 18, 10), c, 7000, 10)
        H.area_light("Under", (0, -6, -18), c, 900, 20, (0.9, 0.95, 1.0))


def camera(view):
    sc = bpy.context.scene
    if sc.camera:
        bpy.data.objects.remove(sc.camera, do_unlink=True)
    cd = bpy.data.cameras.new("Cam")
    cam = bpy.data.objects.new("Camera", cd)
    bpy.context.collection.objects.link(cam)
    sc.camera = cam
    if view == "side":         # 사진 2와 같은 정측면(비교용)
        cd.type = "ORTHO"
        cd.ortho_scale = 600 * S
        cam.location = (0, -60, (50 - 104.5) * S)
        tgt = (0, 0, (50 - 104.5) * S)
        sc.render.resolution_x = 1200 if QUICK else 2000
        sc.render.resolution_y = int(sc.render.resolution_x * 209 / 600)
    elif view == "hero":
        cam.location = (-24, -40, 12)
        tgt = (0.3, 0, -1.6)
        cd.lens = 70
    elif view == "head":
        cam.location = (-17, -19, 5)
        tgt = (-5.2, 0, 0.3)
        cd.lens = 85
        cd.dof.use_dof = True
        cd.dof.aperture_fstop = 8
    else:  # top
        cam.location = (0, -2, 55)
        tgt = (0, 0, 0)
        cd.lens = 70
    d = Vector(tgt) - Vector(cam.location)
    cam.rotation_euler = d.to_track_quat("-Z", "Y").to_euler()
    cd.dof.focus_distance = d.length
    cd.clip_start = 0.5


if __name__ == "__main__":
    build()
    out = os.path.join(HERE, "renders")
    os.makedirs(out, exist_ok=True)
    views = ["side", "hero", "head", "top"] if VIEW == "all" else [VIEW]
    bgs = ["white", "dark"] if BG == "both" else [BG]
    for bg in bgs:
        setup_scene(bg)
        for v in views:
            camera(v)
            bpy.context.scene.render.filepath = os.path.join(out, f"real_{v}_{bg}{'_quick' if QUICK else ''}.png")
            bpy.ops.render.render(write_still=True)
            print("rendered", bpy.context.scene.render.filepath)
    setup_scene("dark")
    camera("hero")
    bpy.ops.wm.save_as_mainfile(filepath=os.path.join(HERE, "kuruma_prawn_real.blend"), compress=True)
    print("saved")
