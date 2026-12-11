# 보리새우 (Kuruma prawn, *Marsupenaeus japonicus*) — Blender 모델

Python 스크립트 하나로 만드는 절차적 모델입니다. 단위는 1 BU = 1 cm이고, 몸길이(이마뿔 끝~꼬리마디 끝)는 약 22 cm입니다.

## 파일

| 파일 | 설명 |
|---|---|
| `kuruma_prawn.blend` | 완성된 장면(모델·재질·조명·카메라). 텍스처가 포함되어 있습니다 |
| `build_prawn.py` | 모델 전체를 다시 만드는 스크립트 |
| `prawn_body_texture.png` | 몸통 줄무늬 텍스처(스크립트가 생성) |
| `renders/` | Cycles 렌더: 측면, 근접 측면, 3/4 뷰, 머리 클로즈업, 위에서 본 모습 |

## 다시 만들기

```bash
blender -b -P build_prawn.py -- --render            # 5개 뷰 전체, 고화질
blender -b -P build_prawn.py -- --render --quick --view side
# 또는 pip install bpy 후
python3 build_prawn.py --render
```

## 구성

- **머리가슴 갑각**: 등 용골, 비스듬한 적갈색 띠
- **이마뿔**: 위쪽 톱니 10개, 아래쪽 톱니 1개
- **배마디 6개**: 각각 따로 만든 껍데기(두께 있음)로, 앞마디 밑으로 겹쳐 들어갑니다. 마디마다 옆판(pleura)이 둥글게 늘어져 헤엄다리 밑동을 덮습니다. 뒤쪽 마디에는 등 용골이 있고, 줄무늬는 배 쪽으로 갈수록 가늘어지며 푸른빛을 띱니다
- **꼬리마디 + 꼬리부채 4장**: 노랑 → 남색 → 적갈색 띠
- **겹눈**(눈자루 포함), **제1더듬이** 2쌍, 몸보다 긴 **제2더듬이**, **더듬이비늘**
- **제3턱다리**, **걷는다리 5쌍**(앞 3쌍은 집게), **헤엄다리 5쌍**(두 갈래)

형태값(`_T/_B/_A` 단면 표, `curvature()` 몸 휘어짐, 다리 `specs`)은 스크립트 위쪽에 모여 있어서 쉽게 고칠 수 있습니다.

## v2: 사진 윤곽 기반 모델 (`prawn_real.py`)

옆모습 사진에서 자동 추출한 등선(`reference/side_profile.json`)과 사진에서 읽은 배선·마디 경계·이마뿔 윤곽을 그대로 써서 형태를 만듭니다.

- 갑각: 각진 단면, 목홈·간홈·옆 능선(범프 맵), 사진과 같은 거의 수평인 적갈색 띠 두 줄
- 이마뿔: 사진 윤곽을 따라 만든 흑갈색 칼날, 위 톱니 9개와 아래 톱니 1개
- 배마디: 옆판 가장자리가 마디마다 둥글게 늘어지고, 경첩선과 흰 테두리가 있음
- 다리: 마디가 곧고 관절에서 꺾이는 체인, 앞 3쌍은 집게
- 헤엄다리·꼬리부채·더듬이비늘: 가장자리 잔털(setae)
- 재질: 젖은 코팅 + 반투명(SSS)

```bash
python3 prawn_real.py --view side --bg white    # 사진 2와 같은 정측면(비교용)
python3 prawn_real.py --view hero --bg dark
python3 prawn_real.py --view head --bg dark
```

## 사진 정합(픽셀 매칭) 워크플로
1. `python3 trace_appendages.py` – 몸통만 렌더 → 사진 마스크와의 잔여 영역을 골격화해 다리·더듬이를 `reference/appendages.json`으로 추출
2. `python3 fit_silhouette.py` – 측면 실루엣 IoU 측정 (현재 0.931)
3. `python3 fit_color.py` – 무조명(albedo) 렌더와 사진의 픽셀 색 오차 측정 (새우 영역 평균 11.9/255, 83% 픽셀이 오차 ≤5)
4. `python3 prawn_real.py --view side --bg match` – 사진과 같은 정사영 카메라로 렌더 → `renders/compare_photo_vs_model.png`
