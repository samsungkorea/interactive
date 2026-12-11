"""
사진 실루엣에서 몸통(모델)이 덮지 못한 부분 = 다리·더듬이·헤엄다리 등을 뼈대(skeleton)로 추적한다.

1) 부속지를 뺀 모델을 사진과 같은 시점·해상도(600x209)로 렌더 → 몸통 마스크
2) 잔여 = 사진 마스크 − 몸통 마스크
3) 잔여를 skeletonize, 거리변환으로 각 점의 반지름, 사진 픽셀에서 색
4) 가지(branch) 단위 폴리라인으로 reference/appendages.json 저장
"""
import json
import os
import sys
import numpy as np
from PIL import Image, ImageFilter

HERE = os.path.dirname(os.path.abspath(__file__))
sys.argv = [sys.argv[0], "--quick", "--app", "none"]
import bpy  # noqa: E402
import prawn_real as P  # noqa: E402
from scipy import ndimage  # noqa: E402
from skimage.morphology import skeletonize  # noqa: E402


def body_mask():
    P.build("none")
    sc = bpy.context.scene
    P.setup_scene("white")
    sc.cycles.samples = 8
    sc.cycles.use_denoising = False
    sc.render.film_transparent = True
    P.camera("side")
    sc.render.resolution_x, sc.render.resolution_y = 600, 209
    path = os.path.join(HERE, "renders", "_body_mask.png")
    sc.render.filepath = path
    bpy.ops.render.render(write_still=True)
    return np.asarray(Image.open(path).convert("RGBA"))[..., 3] > 100


def trace(skel):
    H, W = skel.shape
    pts = set(zip(*np.nonzero(skel)))
    nb8 = [(-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)]

    def nbrs(p):
        return [(p[0] + dy, p[1] + dx) for dy, dx in nb8 if (p[0] + dy, p[1] + dx) in pts]
    deg = {p: len(nbrs(p)) for p in pts}
    nodes = {p for p in pts if deg[p] != 2}
    seen_edges = set()
    branches = []
    for n0 in nodes:
        for nx in nbrs(n0):
            e = frozenset((n0, nx))
            if e in seen_edges:
                continue
            path = [n0, nx]
            seen_edges.add(e)
            prev, cur = n0, nx
            while cur not in nodes:
                nxt = [q for q in nbrs(cur) if q != prev and frozenset((cur, q)) not in seen_edges]
                if not nxt:
                    break
                # 대각선보다 직교 이웃 우선
                nxt.sort(key=lambda q: abs(q[0] - cur[0]) + abs(q[1] - cur[1]))
                q = nxt[0]
                seen_edges.add(frozenset((cur, q)))
                path.append(q)
                prev, cur = cur, q
            branches.append(path)
    # 노드 없는 고리
    rest = pts - {p for b in branches for p in b}
    while rest:
        p0 = rest.pop()
        path = [p0]
        cur = p0
        while True:
            nxt = [q for q in nbrs(cur) if q in rest]
            if not nxt:
                break
            cur = nxt[0]
            rest.discard(cur)
            path.append(cur)
        branches.append(path)
    return branches, deg


def main():
    ref = np.asarray(Image.open(os.path.join(HERE, "reference", "side_mask.png")).convert("L")) > 127
    photo = np.asarray(Image.open(os.path.join(HERE, "reference", "side_photo.png")).convert("RGB")).astype(float)
    body = body_mask()
    bd = ndimage.binary_dilation(body, iterations=1)
    res = ref & ~bd
    lab, n = ndimage.label(res, structure=np.ones((3, 3)))
    sizes = ndimage.sum(res, lab, range(1, n + 1))
    keep = np.isin(lab, [i + 1 for i, s in enumerate(sizes) if s >= 12])
    res = keep
    # 잔여 부분의 두께는 '사진 마스크 전체' 기준으로 재야 몸에 붙은 다리 밑동이 얇아지지 않음
    dist = ndimage.distance_transform_edt(ref)
    dist_res = ndimage.distance_transform_edt(res)
    sk = skeletonize(res)
    branches, deg = trace(sk)
    out = []
    rng = np.random.default_rng(3)
    for b in branches:
        if len(b) < 3:
            continue
        arr = np.array([(x, y) for (y, x) in b], float)
        r = np.array([min(dist[y, x], dist_res[y, x] + 2.5) for (y, x) in b])
        # 끝점은 반지름만큼 연장(뼈대는 실제 끝보다 짧다)
        for end in (0, -1):
            yx = b[end]
            if deg.get(yx, 2) == 1 and len(arr) >= 3:
                kk = min(3, len(arr) - 1)
                d = arr[end] - arr[kk if end == 0 else -1 - kk]
                nrm = np.linalg.norm(d)
                if nrm > 0:
                    ext = arr[end] + d / nrm * r[end]
                    if end == 0:
                        arr = np.vstack([ext, arr]); r = np.concatenate([[0.6], r])
                    else:
                        arr = np.vstack([arr, ext]); r = np.concatenate([r, [0.6]])
        # 평활
        if len(arr) >= 5:
            k = np.ones(3) / 3
            sm = arr.copy()
            sm[1:-1, 0] = np.convolve(arr[:, 0], k, "valid")
            sm[1:-1, 1] = np.convolve(arr[:, 1], k, "valid")
            arr = sm
        cols = []
        for x, y in arr:
            xi, yi = int(round(min(max(x, 0), 599))), int(round(min(max(y, 0), 208)))
            win = photo[max(0, yi - 1):yi + 2, max(0, xi - 1):xi + 2].reshape(-1, 3)
            cols.append(np.median(win, 0).tolist())
        out.append({"pts": arr.round(2).tolist(), "r": np.round(r, 2).tolist(), "rgb": cols,
                    "depth": float(rng.random())})
    json.dump(out, open(os.path.join(HERE, "reference", "appendages.json"), "w"))
    print(f"branches {len(out)}, residual px {int(res.sum())}")
    vis = np.zeros(ref.shape + (3,), np.uint8) + 20
    vis[body] = (90, 90, 90)
    vis[res] = (200, 160, 60)
    vis[sk] = (255, 40, 40)
    Image.fromarray(vis).resize((1200, 418), Image.NEAREST).save(os.path.join(HERE, "renders", "_residual.png"))


if __name__ == "__main__":
    main()
