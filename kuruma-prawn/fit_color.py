"""
사진 2와 같은 시점·해상도(600x209)로 렌더해 픽셀 색 오차를 잰다.

  python3 fit_color.py [출력 png]

출력: 전체 이미지 평균 절대 오차(0~255), 새우 영역 평균 오차, 오차 5 이하 픽셀 비율
이미지: 위 = 사진, 가운데 = 렌더, 아래 = |차이| ×4
"""
import os
import sys
import numpy as np
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
sys.argv = [sys.argv[0], "--quick"] + [a for a in sys.argv[1:] if not a.endswith(".png")]
OUT = next((a for a in sys.argv if a.endswith(".png")), os.path.join(HERE, "renders", "fit_color.png"))
import bpy  # noqa: E402
import prawn_real as P  # noqa: E402


def main(out):
    P.build()
    sc = bpy.context.scene
    P.setup_scene("match")
    sc.cycles.samples = 128
    sc.cycles.use_denoising = True
    P.camera("side")
    sc.render.resolution_x, sc.render.resolution_y = 600, 209
    path = os.path.join(HERE, "renders", "_match.png")
    sc.render.filepath = path
    bpy.ops.render.render(write_still=True)

    photo = np.asarray(Image.open(os.path.join(HERE, "reference", "side_photo.png")).convert("RGB")).astype(float)
    mask = np.asarray(Image.open(os.path.join(HERE, "reference", "side_mask.png")).convert("L")) > 127
    r0 = Image.open(path).convert("RGBA")
    bg = Image.new("RGBA", r0.size, (255, 255, 255, 255))
    bg.alpha_composite(r0)
    ren = np.asarray(bg.convert("RGB")).astype(float)
    diff = np.abs(ren - photo).mean(2)
    print(f"평균 오차 전체 {diff.mean():.2f} | 새우 영역 {diff[mask].mean():.2f} | "
          f"오차≤5 픽셀 {(diff <= 5).mean() * 100:.1f}% | 오차≤15 {(diff <= 15).mean() * 100:.1f}%")
    heat = np.clip(diff * 4, 0, 255).astype(np.uint8)
    stack = np.concatenate([photo.astype(np.uint8), ren.astype(np.uint8),
                            np.repeat(heat[..., None], 3, 2)], 0)
    Image.fromarray(stack).resize((1200, 1254), Image.NEAREST).save(out)


if __name__ == "__main__":
    main(OUT)
