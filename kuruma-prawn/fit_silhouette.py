"""
사진 2(600x209)와 같은 정측면·해상도로 실루엣을 렌더해 사진 마스크와 픽셀 단위로 비교한다.

  python3 fit_silhouette.py [출력 diff png]

출력: IoU(전체/몸통), 사진에만 있는 픽셀 수, 모델에만 있는 픽셀 수, diff 이미지
  diff 색:  흰색 = 둘 다,  빨강 = 사진에만(모델이 모자람),  파랑 = 모델에만(모델이 넘침)
"""
import os
import sys
import numpy as np
import bpy
from PIL import Image, ImageFilter

HERE = os.path.dirname(os.path.abspath(__file__))
sys.argv = [sys.argv[0], "--quick"] + sys.argv[1:]
import prawn_real as P

REF_MASK = os.path.join(HERE, "reference", "side_mask.png")


def render_mask(path):
    P.build()
    sc = bpy.context.scene
    P.setup_scene("white")
    sc.render.engine = "CYCLES"
    sc.cycles.samples = 8
    sc.cycles.use_denoising = False
    sc.render.film_transparent = True
    sc.render.resolution_percentage = 100
    P.camera("side")
    sc.render.resolution_x = 600
    sc.render.resolution_y = 209
    sc.render.filepath = path
    bpy.ops.render.render(write_still=True)


def compare(render_path, out_png):
    ref = np.asarray(Image.open(REF_MASK).convert("L")) > 127
    a = np.asarray(Image.open(render_path).convert("RGBA"))[..., 3] > 100
    inter = (ref & a).sum()
    union = (ref | a).sum()
    # 몸통만(가는 부속지 제외): 열림 연산
    def opened(m):
        im = Image.fromarray((m * 255).astype(np.uint8))
        return np.asarray(im.filter(ImageFilter.MinFilter(9)).filter(ImageFilter.MaxFilter(9))) > 127
    rb, ab = opened(ref), opened(a)
    iou_body = (rb & ab).sum() / max(1, (rb | ab).sum())
    vis = np.zeros(ref.shape + (3,), np.uint8) + 30
    vis[ref & a] = (235, 235, 235)
    vis[ref & ~a] = (230, 40, 40)
    vis[~ref & a] = (50, 90, 240)
    Image.fromarray(vis).resize((1200, 418), Image.NEAREST).save(out_png)
    print(f"IoU 전체 {inter / union:.3f} | 몸통 {iou_body:.3f} | 사진에만 {int((ref & ~a).sum())} px"
          f" | 모델에만 {int((~ref & a).sum())} px")
    return inter / union, iou_body


if __name__ == "__main__":
    out = sys.argv[-1] if sys.argv[-1].endswith(".png") else os.path.join(HERE, "renders", "fit_diff.png")
    tmp = os.path.join(HERE, "renders", "_mask_render.png")
    render_mask(tmp)
    compare(tmp, out)
