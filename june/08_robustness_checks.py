#!/usr/bin/env python
# coding: utf-8

# # 08 · 어려운 상황에서도 잘 잡나 (강사님 피드백 2번, 학습 없음)
#
# **왜:** 공통 360장(대회 44 + AI Hub 316)에서는 거의 만점이지만, 이 사진들은 같은 스튜디오 조건(연회색 배경 · 주백색 조명 · 위에서 촬영)이다. 사진이 작아지거나, 가려지거나, 어둡거나, 흔들리거나, 알약이 아예 없을 때 어디서 무너지는지 본다. 학습은 하지 않고, 07의 모델들(YOLO · H2 · RT-DETR · 0.99957 조합)을 그대로 쓴다.
#
# | 섹션 | 내용 | 예측 | 결과 |
# |---|---|---|---|
# | 0. 준비 | 07의 360장 정답 · 모델 3개 · 평가 코드 · 0.99957 조합 방식 | | |
# | 1. 촬영 각도별 | AI Hub 316장을 카메라 각도 70° · 75° · 90°로 나눠 채점 (07 예측 재사용) | 없음 | |
# | 2. 시험지 변형 | 작게 · 가림 · 어둡게 · 밝게 · 흐림 · 노이즈 · 90° 회전 → 조건별 점수와 원본 대비 하락 | 조건마다 360장 | |
# | 3. 오탐 | 알약 없는 사진(검증 사진의 배경만 잘라낸 것 + 휴대폰 사진)에서 알약을 잡는지 | 있음 | |
# | 4. 대표 모델 43번 | 2절 10조건 · 촬영 각도 · 3절 오탐을 43번(재호님 패키지 `PillDetector`)으로 다시 측정 | 조건마다 360장 · 오탐 64장 | |
# | 5. 발표 그림 | slide13 그림 4개를 43번 기준으로 그림 → `data/slide_figures/*_43번.png` | 없음 | |
#
# - 오해택님의 직접 촬영 테스트와 겹치지 않게, 여기서는 **이미 있는 사진을 바꾸는 테스트**와 **알약 없는 사진**만 한다.
# - 결과는 시트 '추가 실험' 탭 2절에 적는다 (작성자 이준).
# - 점수는 대회 지표 mAP@[0.75:0.95] (07과 같은 `scripts/evaluate.py`). "찾은 비율"은 정답 박스 중 같은 종류 박스가 IoU 0.5 이상으로 하나라도 있는 비율(점수 0.25 이상) → 점수가 떨어졌을 때 **못 찾아서**인지 **경계가 어긋나서**인지 나눠 보려는 값.

# ## 0. 준비
# - 360장 목록 · 정답: `data/ensemble/val360.json` (07에서 저장)
# - 모델: YOLO = Hoya-00님 epoch33 + epoch24 좌표 평균(07 5번과 같음) · H2 = 소라님 Faster R-CNN(`predict_h2.py`와 같은 처리, 경로 대신 사진을 직접 넣도록만 바꿈) · RT-DETR = 07에서 학습한 `june_rtdetr_l_118/last.pt`
# - 0.99957 조합 = YOLO + H2 + RT-DETR(B 후처리) WBF 2:1:0.25 (07 8-2와 같음)
# - YOLO·RT-DETR은 MPS, H2는 CPU(소라님 코드와 같게). 07은 YOLO를 CPU로 돌렸으므로 원본 점수가 소수점 넷째 자리에서 조금 다를 수 있음 → 2절 원본 행으로 확인

# In[11]:


# ── 0. 준비: 정답 · 평가 · 모델 (예측 없음) ──
import json, time, gc, zlib, random, csv, importlib.util
from pathlib import Path
from statistics import mean
from collections import defaultdict
import numpy as np
import torch
from PIL import Image, ImageEnhance, ImageFilter, ImageDraw, ImageOps
from ultralytics import YOLO, RTDETR

ROOT   = Path("..").resolve()
DATA   = ROOT / "data/processed/aihub118_june"
ENS    = ROOT / "data/ensemble"                                   # 07 결과
OUT    = ROOT / "data/robustness"; (OUT / "preds").mkdir(parents=True, exist_ok=True)
TEAM   = Path.home() / "Downloads/pill118_team"                   # Hoya-00님 YOLO
H2_DIR = Path.home() / "Downloads/H2_weights_and_config"          # 소라님 H2
RT_W   = ROOT / "data/runs/june_rtdetr_l_118/weights/last.pt"     # 07 RT-DETR
DEVICE = "mps" if torch.backends.mps.is_available() else "cpu"

def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
    return mod

metric = load_module("team_eval", ROOT / "scripts/evaluate.py")    # mAP@0.75–0.95
yh     = load_module("reproduce_yh", ENS / "sora/reproduce_yh.py") # 소라님 wbf()
h2mod  = load_module("predict_h2", H2_DIR / "predict_h2.py")
idx2code = {int(k): int(v) for k, v in json.load(open(DATA / "class_map.json")).items()}

v360  = json.load(open(ENS / "val360.json"))
names = v360["images"]
comp  = set(v360["comp"])
truth = [(n, c, tuple(b)) for n, c, b in v360["truth"]]
truth_by = defaultdict(list)
for n, c, b in truth:
    truth_by[n].append((c, b))
IMG    = {n: DATA / "images/val" / n for n in names}
GROUPS = {"전체": set(names), "대회": comp, "AI Hub": set(names) - comp}
assert all(p.exists() for p in IMG.values()), "검증 사진 경로 확인"

def post_b(rows, minimum=0.25, limit=4, dup=0.7):
    """B 후처리: 0.25 이상 · 클래스 무관 IoU 0.7 초과 중복 제거 · 최대 4개 · 없으면 최고점 1개"""
    kept = []
    for row in rows:
        if row[1] < minimum: break
        if any(metric.box_iou(row[2:], k[2:]) > dup for k in kept): continue
        kept.append(row)
        if len(kept) == limit: break
    return kept or rows[:1]

def average_24_33(r33, r24):
    """07 5번과 같음: 33 박스마다 같은 클래스 24 박스(IoU ≥ 0.5)와 좌표 1:1 평균"""
    out = []
    for c, s, *b in r33:
        iou, o = max(((metric.box_iou(b, o[2:]), o) for o in r24 if o[0] == c), key=lambda t: t[0], default=(0, None))
        out.append([c, s, *([(u + v) / 2 for u, v in zip(b, o[2:])] if iou >= 0.5 else b)])
    return out

def combo(y, h, r):
    """0.99957 조합: YOLO + H2 + RT-DETR(B 후처리) WBF 2:1:0.25"""
    return yh.wbf([y, h, post_b(r)], [2.0, 1.0, 0.25])

def score(preds, truth_list, groups=GROUPS):
    """preds {파일명: [[코드, 점수, x1, y1, x2, y2]]} → {그룹: mAP@0.75–0.95}"""
    res = {}
    for g, ids in groups.items():
        t = [x for x in truth_list if x[0] in ids]
        if not t: continue
        m = metric.evaluate(t, [(n, c, s, tuple(b)) for n, rows in preds.items() if n in ids for c, s, *b in rows])
        res[g] = mean(m.values())
    return res

def found_rate(preds, truth_list, iou=0.5, min_score=0.25):
    """정답 박스 중 같은 종류 박스(점수 ≥ 0.25)가 IoU 0.5 이상으로 있는 비율 = '찾기는 했나'"""
    by = defaultdict(list)
    for n, rows in preds.items():
        for c, s, *b in rows:
            if s >= min_score: by[(n, c)].append(b)
    return sum(any(metric.box_iou(t, b) >= iou for b in by[(n, c)]) for n, c, t in truth_list) / len(truth_list)

# 모델 (MPS 메모리를 아끼려고 한 번만 올림)
yolo33 = YOLO(str(TEAM / "models/epoch32.pt"))                  # 파일명 32 = 33번째 에포크
yolo24 = YOLO(str(TEAM / "reference/02/weights/epoch24.pt"))
rt     = RTDETR(str(RT_W))
h2_model, label_to_cat = h2mod.load_model(torch.device("cpu"))

def yolo_rows(model, img):
    r = model.predict(source=img, imgsz=640, conf=0.001, iou=0.7, max_det=300, device=DEVICE, verbose=False)[0]
    H, W = r.orig_shape
    rows = [[int(model.names[int(c)][2:]), s, max(0, x1), max(0, y1), min(W, x2), min(H, y2)]
            for (x1, y1, x2, y2), c, s in zip(r.boxes.xyxy.tolist(), r.boxes.cls.tolist(), r.boxes.conf.tolist())]
    return sorted(rows, key=lambda t: -t[1])

def yolo_used(img):
    return average_24_33(post_b(yolo_rows(yolo33, img)), post_b(yolo_rows(yolo24, img)))

def rt_rows(img):
    r = rt.predict(source=img, imgsz=640, conf=0.001, max_det=300, device=DEVICE, verbose=False)[0]
    H, W = r.orig_shape
    rows = [[idx2code[int(c)], s, max(0, x1), max(0, y1), min(W, x2), min(H, y2)]
            for (x1, y1, x2, y2), c, s in zip(r.boxes.xyxy.tolist(), r.boxes.cls.tolist(), r.boxes.conf.tolist())]
    return sorted(rows, key=lambda t: -t[1])

@torch.no_grad()
def h2_rows(img):
    """소라님 predict()와 같은 처리 (경로 대신 PIL 사진)"""
    image = np.array(img.convert("RGB"))
    tensor = torch.from_numpy(image).permute(2, 0, 1).float() / 255.0
    out = h2_model([tensor])[0]
    h, w = image.shape[:2]
    rows = []
    for (x1, y1, x2, y2), s, l in zip(out["boxes"].tolist(), out["scores"].tolist(), out["labels"].tolist()):
        x1, y1, x2, y2 = max(0.0, x1), max(0.0, y1), min(float(w), x2), min(float(h), y2)
        if x2 - x1 > 0 and y2 - y1 > 0 and l in label_to_cat:
            rows.append([label_to_cat[l], s, x1, y1, x2, y2])
    return rows

def predict_all(img):
    return {"YOLO": yolo_used(img), "H2": h2_rows(img), "RT-DETR": rt_rows(img)}

def free():
    gc.collect()
    if DEVICE == "mps": torch.mps.empty_cache()

print(f"360장 = 대회 {len(comp)} + AI Hub {len(names) - len(comp)} · 정답 {len(truth)}박스 · 장치 {DEVICE}")


# ## 1. 촬영 각도별 점수 (예측 없음, 07 저장 결과 재사용)
# - AI Hub 파일 이름 끝의 `_70_000_200` 같은 숫자 중 **70 · 75 · 90이 카메라 각도**(JSON의 `camera_la`). 90은 바로 위, 70은 비스듬히.
# - AI Hub JSON을 확인해 보니 배경은 거의 모두 연회색(1,264개 중 1,260개), 조명은 모두 주백색 → **배경·조명별로는 나눌 수 없고 각도만 나눌 수 있음**. 이것 자체가 "학습 데이터의 촬영 조건이 좁다"는 한계 근거.
# - 대회 44장은 파일 이름에 각도가 없어서 제외.

# In[9]:


# ── 1. 촬영 각도별 (07 예측 재사용) ──
saved = {"YOLO": json.load(open(ENS / "yolo_used_val360.json")),
         "H2": json.load(open(ENS / "h2_raw_val360.json")),
         "RT-DETR": json.load(open(ENS / "rtdetr_raw_val360.json"))}
saved["0.99957 조합"] = {n: combo(saved["YOLO"][n], saved["H2"][n], saved["RT-DETR"][n]) for n in names}

ANGLES = {f"{a}°": {n for n in names if n not in comp and n.split("_")[5] == a} for a in ("70", "75", "90")}
print("장수:", {k: len(v) for k, v in ANGLES.items()})
print(f"{'모델':14s} | " + " | ".join(f"{k:>8s}" for k in ANGLES))
for m, preds in saved.items():
    res = score(preds, truth, ANGLES)
    print(f"{m:14s} | " + " | ".join(f"{res[k]:8.5f}" for k in ANGLES))


# ### 1절 결과 (12/16)
# | 모델 | 70° (108장) | 75° (105장) | 90° (103장) |
# |---|---|---|---|
# | YOLO | 0.96339 | 0.97156 | 0.97320 |
# | H2 | 0.93901 | 0.94431 | 0.94758 |
# | RT-DETR | 0.98371 | 0.98205 | 0.98849 |
# | 0.99957 조합 | 0.98351 | 0.98834 | 0.99074 |
#
# - 네 모델 모두 **바로 위(90°)에서 가장 높음**. YOLO · H2 · 조합은 가장 비스듬한 70°에서 가장 낮음 (조합 차이 0.007)
# - 차이는 작고 각도마다 약 105장이라 큰 결론은 어려움. 대회 test도 위에서 찍은 사진이라 영향이 적었을 것
# - 배경 · 조명은 AI Hub 데이터 안에서 거의 바뀌지 않아 조건별로 나눌 수 없었음 → 학습 데이터의 촬영 조건이 좁다는 한계

# ## 2. 시험지 변형 → 조건별 점수
# 같은 360장을 아래처럼 바꾸고, **정답 박스도 같이 옮긴다**(작게 · 회전). 사진 저장 없이 메모리에서 바로 예측하고, 조건마다 예측을 `data/robustness/preds/조건.json`에 저장 → 끊겨도 다시 실행하면 끝난 조건은 건너뜀.
#
# | 조건 | 바꾸는 방법 | 실제 상황 |
# |---|---|---|
# | 작게 0.6 · 0.4 | 사진을 60% · 40%로 줄여 가운데에 두고, 남는 곳은 가장자리 색으로 채움 | 멀리서 찍음 |
# | 가림 20% · 40% | 알약마다 한 변(무작위, 사진마다 고정)에서 박스의 20% · 40%를 회색 사각형으로 덮음. **정답은 가리기 전 전체 박스** | 손가락 · 포장 · 다른 물건 |
# | 어둡게 0.5 · 밝게 1.6 | 밝기 배율 | 조명 |
# | 흐림 r2 · r4 | 가우시안 블러 반지름 2 · 4px | 초점 · 손떨림 |
# | 노이즈 σ15 | 픽셀마다 정규분포 잡음 | 어두운 곳 휴대폰 사진 |
# | 회전 90° | 시계 방향 90° (박스 좌표가 정확히 바뀌는 회전만) | 휴대폰을 옆으로 들고 찍음 |
#
# - **겹침**은 사진을 합성하면 정답을 만들기 어려워 여기서는 하지 않음 (오해택님 직접 촬영에서 확인).
# - 예상 시간: 조건 1개에 YOLO 2번 + RT-DETR(MPS) + H2(CPU) × 360장. 먼저 `원본`만 돌려 걸린 시간을 보고 나머지를 돌린다. 오래 걸리면 `RUN`에서 조건을 줄인다.

# In[ ]:


# ── 2-1. 변형 함수 + 예시 그림 (예측 없음) ──
def border_color(img):
    a = np.asarray(img)
    edge = np.concatenate([a[0], a[-1], a[:, 0], a[:, -1]])
    return tuple(int(x) for x in np.median(edge, axis=0))

def small(s):
    def f(img, boxes, name):
        W, H = img.size; w, h = round(W * s), round(H * s)
        sx, sy, ox, oy = w / W, h / H, (W - w) // 2, (H - h) // 2
        canvas = Image.new("RGB", (W, H), border_color(img))
        canvas.paste(img.resize((w, h), Image.LANCZOS), (ox, oy))
        return canvas, [(c, (x1 * sx + ox, y1 * sy + oy, x2 * sx + ox, y2 * sy + oy)) for c, (x1, y1, x2, y2) in boxes]
    return f

def occlude(frac):
    def f(img, boxes, name):
        img = img.copy(); d = ImageDraw.Draw(img)
        rnd = random.Random(zlib.crc32(name.encode()))           # 사진마다 같은 변을 가림 (다시 돌려도 같음)
        for c, (x1, y1, x2, y2) in boxes:
            w, h = x2 - x1, y2 - y1
            side = rnd.choice("LRTB")
            r = {"L": (x1, y1, x1 + w * frac, y2), "R": (x2 - w * frac, y1, x2, y2),
                 "T": (x1, y1, x2, y1 + h * frac), "B": (x1, y2 - h * frac, x2, y2)}[side]
            d.rectangle(r, fill=(128, 128, 128))
        return img, boxes
    return f

def brightness(k):
    return lambda img, boxes, name: (ImageEnhance.Brightness(img).enhance(k), boxes)

def blur(r):
    return lambda img, boxes, name: (img.filter(ImageFilter.GaussianBlur(r)), boxes)

def noise(sigma):
    def f(img, boxes, name):
        rng = np.random.default_rng(zlib.crc32(name.encode()))
        a = np.asarray(img).astype(np.float32) + rng.normal(0, sigma, (img.size[1], img.size[0], 3))
        return Image.fromarray(np.clip(a, 0, 255).astype(np.uint8)), boxes
    return f

def rot90(img, boxes, name):
    """시계 방향 90°: (x, y) → (H − y, x)"""
    W, H = img.size
    return img.transpose(Image.ROTATE_270), [(c, (H - y2, x1, H - y1, x2)) for c, (x1, y1, x2, y2) in boxes]

CONDS = {   # 파일 이름용 키: (표시 이름, 변형 함수)
    "orig":     ("원본", None),
    "small60":  ("작게 0.6", small(0.6)),
    "small40":  ("작게 0.4", small(0.4)),
    "occ20":    ("가림 20%", occlude(0.2)),
    "occ40":    ("가림 40%", occlude(0.4)),
    "dark50":   ("어둡게 0.5", brightness(0.5)),
    "bright160":("밝게 1.6", brightness(1.6)),
    "blur2":    ("흐림 r2", blur(2)),
    "blur4":    ("흐림 r4", blur(4)),
    "noise15":  ("노이즈 σ15", noise(15)),
    "rot90":    ("회전 90°", rot90),
}

# 예시 그림: 대회 사진 2장을 조건별로 (초록 = 바뀐 정답 박스) → 발표 그림 후보
samples = [sorted(comp)[0], sorted(comp)[2]]   # 016232 조합 75° · 016262 조합 70°
tiles = []
for key, (label, fn) in CONDS.items():
    for n in samples:
        img, boxes = Image.open(IMG[n]).convert("RGB"), truth_by[n]
        if fn: img, boxes = fn(img, boxes, n)
        d = ImageDraw.Draw(img)
        for c, b in boxes:
            d.rectangle(b, outline=(0, 200, 0), width=6)
        d.text((10, 10), label, fill=(255, 0, 0))
        img.thumbnail((300, 300)); tiles.append(img)
cols = len(samples) * 4
grid = Image.new("RGB", (300 * cols, 300 * ((len(tiles) + cols - 1) // cols)), "white")
for i, t in enumerate(tiles):
    grid.paste(t, ((i % cols) * 300, (i // cols) * 300))
grid.save(OUT / "conditions_examples.png")
grid


# In[ ]:


# ※ 대표 모델 선정 전(44번 점수) 그림. 발표에는 5-2(43번)를 씀
# ── 발표용 예시 그림: 대회 사진 1장 · 6가지 조건 · 한글 큰 글자 ──
from PIL import ImageFont
SHOW = ["orig", "small40", "occ20", "bright160", "blur4", "rot90"]
SCORE = {"orig": 0.98643, "small40": 0.93425, "occ20": 0.44279,          # ← 추가 ①: 0.99957 조합 점수
         "bright160": 0.97058, "blur4": 0.96334, "rot90": 0.76827}
n = sorted(comp)[0]
font = ImageFont.truetype("/System/Library/Fonts/AppleSDGothicNeo.ttc", 40)   # 맥 기본 한글 글꼴
TILE = 500
tiles = []
for key in SHOW:
    label, fn = CONDS[key]
    label = f"{label} · {SCORE[key]:.3f}"                                # ← 추가 ②: 이름 옆에 점수
    img, boxes = Image.open(IMG[n]).convert("RGB"), truth_by[n]
    if fn: img, boxes = fn(img, boxes, n)
    d = ImageDraw.Draw(img)
    for c, b in boxes:
        d.rectangle(b, outline=(0, 200, 0), width=8)
    img.thumbnail((TILE, TILE))
    tile = Image.new("RGB", (TILE, TILE + 60), "white")          # 위 60px에 조건 이름
    tile.paste(img, ((TILE - img.width) // 2, 60 + (TILE - img.height) // 2))
    ImageDraw.Draw(tile).text((TILE // 2, 30), label, fill=(0, 0, 0), font=font, anchor="mm")
    tiles.append(tile)
grid = Image.new("RGB", (TILE * 3, (TILE + 60) * 2), "white")   # 3열 × 2줄
for i, t in enumerate(tiles):
    grid.paste(t, ((i % 3) * TILE, (i // 3) * (TILE + 60)))
grid.save(OUT / "conditions_examples_slide.png")
grid


# In[5]:


# ── 2-2. 조건별 예측 (오래 걸림, 끝난 조건은 건너뜀) ──
RUN = list(CONDS)            # 먼저 원본만 → 시간 확인 후 list(CONDS)로 바꿔 전체 실행

def run_condition(key):
    path = OUT / "preds" / f"{key}.json"
    if path.exists():
        return json.load(open(path))
    label, fn = CONDS[key]
    preds, tr, t0 = {"YOLO": {}, "H2": {}, "RT-DETR": {}}, [], time.time()
    for i, n in enumerate(names, 1):
        img, boxes = Image.open(IMG[n]).convert("RGB"), truth_by[n]
        if fn: img, boxes = fn(img, boxes, n)
        tr += [(n, c, list(b)) for c, b in boxes]
        for m, rows in predict_all(img).items():
            preds[m][n] = rows
        if i % 60 == 0:
            print(f"  {label} {i}/{len(names)} · {time.time() - t0:.0f}초", flush=True)
            free()
    free()
    data = {"truth": tr, "preds": preds, "sec": round(time.time() - t0)}
    json.dump(data, open(path, "w"))
    print(f"{label}: {data['sec']}초")
    return data

for key in RUN:
    run_condition(key)


# In[6]:


# ── 2-3. 조건별 점수표 (예측이 끝난 조건만) ──
# 07 기준(360장): YOLO 0.96896 · H2 0.94494 · RT-DETR 0.98239 · 0.99957 조합 0.98643 → 원본 행이 이와 비슷해야 함
MODELS = ["YOLO", "H2", "RT-DETR", "0.99957 조합"]
rows_out, base = [], None
print(f"{'조건':12s} | " + " | ".join(f"{m:>22s}" for m in MODELS) + "   (mAP75-95 [원본 대비] · 찾은 비율)")
for key, (label, _) in CONDS.items():
    path = OUT / "preds" / f"{key}.json"
    if not path.exists():
        continue
    d = json.load(open(path))
    tr = [(n, c, tuple(b)) for n, c, b in d["truth"]]
    P = dict(d["preds"])
    P["0.99957 조합"] = {n: combo(P["YOLO"][n], P["H2"][n], P["RT-DETR"][n]) for n in names}
    res = {m: (score(P[m], tr), found_rate(P[m], tr)) for m in MODELS}
    if key == "orig":
        base = res
    cells = []
    for m in MODELS:
        s, fr = res[m][0]["전체"], res[m][1]
        diff = f"[{s - base[m][0]['전체']:+.3f}]" if base and key != "orig" else " " * 8
        cells.append(f"{s:.4f} {diff} {fr:6.1%}")
        rows_out.append({"조건": label, "모델": m, "mAP75-95 전체": round(s, 5),
                         "대회": round(res[m][0]["대회"], 5), "AI Hub": round(res[m][0]["AI Hub"], 5),
                         "원본 대비": round(s - base[m][0]["전체"], 5) if base else "", "찾은 비율": round(fr, 4),
                         "예측 시간(초)": d["sec"]})
    print(f"{label:12s} | " + " | ".join(f"{c:>22s}" for c in cells))

with open(OUT / "results_conditions.csv", "w", newline="", encoding="utf-8-sig") as f:
    w = csv.DictWriter(f, fieldnames=list(rows_out[0])); w.writeheader(); w.writerows(rows_out)
print(f"\n저장: {OUT / 'results_conditions.csv'} (시트 '추가 실험' 2절에 옮길 때 사용)")


# ### 2절 결과 (12/16)
# **조건별 원본 대비 변화** (mAP75-95, 괄호는 찾은 비율)
#
# | 조건 | YOLO | H2 | RT-DETR | 0.99957 조합 |
# |---|---|---|---|---|
# | 작게 0.6 | −0.005 | **−0.802** (10.7%) | −0.003 | −0.019 |
# | 작게 0.4 | −0.138 | **−0.940** (0%) | −0.051 | −0.052 |
# | 가림 20% | **−0.715** (97.6%) | −0.266 | **−0.689** (99.1%) | −0.544 |
# | 가림 40% | **−0.964** (96.0%) | −0.611 | **−0.912** (97.0%) | −0.947 |
# | 어둡게 0.5 | −0.002 | 0.000 | −0.002 | 0.000 |
# | 밝게 1.6 | **−0.101** | −0.030 | −0.007 | −0.016 |
# | 흐림 r2 | −0.003 | −0.011 | −0.002 | −0.002 |
# | 흐림 r4 | −0.015 | −0.145 | −0.015 | −0.023 |
# | 노이즈 σ15 | −0.046 | −0.146 | −0.017 | −0.025 |
# | 회전 90° | −0.291 | −0.233 | **−0.384** | −0.218 |
#
# 1. **가림: 못 찾는 게 아니라 보이는 부분만 박스로 그림.** 점수는 0.25~0.04까지 떨어지지만 찾은 비율(IoU 0.5)은 96~99% 그대로 → 알약도 찾고 종류도 맞히는데, 가려진 부분을 뺀 박스라 IoU 0.75를 못 넘음 = **위치(박스 범위) 문제**. #36에서 남은 질문(분류 오류 vs 위치 오차)의 답. H2가 가장 덜 떨어짐 → 2단계 모델이 알약 전체 모양을 추정하는 경향으로 보임
# 2. **H2는 알약 크기에 매우 민감.** 작게 0.6에서 박스 위치는 거의 맞는데 종류를 대부분 K-023203 한 가지로 높은 점수(0.9 이상)로 틀림 (예: 3351 · 16262 → 둘 다 23203, 0.97). 학습 사진의 알약 크기가 거의 일정해서 크기를 종류 단서로 쓴 것으로 보임. YOLO · RT-DETR은 크기 변화에 강함. (23203은 3절에서 콩을 착각한 약과 같음)
# 3. **회전 90°에 모든 모델이 약함** (조합 −0.218, 찾은 비율도 하락). 학습 사진이 모두 같은 방향이고 좌우 반전도 꺼서, 각인 글자 방향이 바뀌면 종류를 헷갈리는 것으로 보임
# 4. **어둡게 · 약한 흐림은 거의 영향 없음.** 밝게 1.6은 YOLO만 −0.10으로 크게 흔들림. 노이즈 · 강한 흐림은 H2가 가장 약함
# 5. **RT-DETR이 가장 튼튼함** (회전 · 가림 제외 모든 조건에서 하락이 가장 작음). 조합은 작게 · 노이즈 · 흐림 r4에서 RT-DETR 단독보다 낮음 → 깨끗한 사진에 맞춘 앙상블 비율이라 조건이 나빠지면 H2가 조합을 끌어내림
#
# **재호님 결과(#36, YOLO, 보정 검증 968장)와 비교:** 축소 50% −1.11%p (여기 YOLO 60% −0.5%p · 40% −13.8%p), 밝기 50% −0.27%p (여기 −0.2%p), 흐림 σ4 −0.71%p (여기 −1.5%p), 왼쪽 25% 가림 −88.9%p (여기 20% −71.5%p · 40% −96.4%p) → 시험지와 가림 방향이 달라도 방향 · 크기가 같아 서로 뒷받침함
#
# **개선하려면:** 크기 · 회전 · 밝기 증강을 학습에 넣기 (특히 H2), 가림은 "보이는 부분 vs 전체 알약" 중 어떤 박스를 정답으로 할지 서비스 기준부터 정하기, 앙상블 비율을 깨끗한 사진만이 아니라 어려운 조건에서도 확인하기
#
# **한계:** 실제 사진이 아니라 합성 변형. 가림은 회색 사각형이고 정답은 가리기 전 전체 박스. 360장 중 AI Hub 316장은 같은 스튜디오 조건

# ## 3. 오탐: 알약이 아닌 사진
# - **사진 64장:** 무료 이미지 사이트에서 모은 사진을 `data/robustness/no_pill/`에 `종류_번호.jpg`로 저장 (테스트용, 저장소에 올리지 않음). 정답이 "박스 0개"라 라벨링 없음.
#   - 알약과 닮은 물건 44장: candy 10 · button 8 · coin 8 · bead 6 · bean 6 · snack 6
#   - 빈 배경 20장 (empty): 나무 탁자 · 종이 · 콘크리트 · 가죽 · 물 · 빈 접시 · 빈 유리병 · 빈 약병 · 손바닥
#   - 실제 형식은 AVIF, 가로 500px. 대회 사진(위에서 찍은 트레이, 976×1280)과 배경 · 각도 · 크기가 모두 다름
# - **보는 것:** 사진마다 가장 높은 점수, 점수 0.25 · 0.5 · 0.75 이상 박스가 하나라도 나온 사진 비율 (종류별), 무엇을 무슨 약으로 잡았는지
# - **주의:** 대회 제출에 쓴 B 후처리는 "박스가 없으면 최고점 1개를 남김"이라, **제출 방식 그대로면 알약이 없는 사진에도 항상 박스가 1개 나옴**
# - **뺀 것 (12/16):** 처음에는 AI Hub 검증 사진에서 정답 박스와 안 겹치는 모서리 1/4을 잘라 "배경만 있는 사진"으로 쓰려 했으나, 4장밖에 안 나왔고 **4장 모두 실제 알약이 들어 있었음** → 오탐이 아니라 정답 라벨 오류 (아래 결과 참고)

# In[8]:


# ── 3. 오탐: 알약이 아닌 사진 (닮은 물건 · 빈 배경) ──
NEG = OUT / "no_pill"; NEG.mkdir(exist_ok=True)
MODELS = ["YOLO", "H2", "RT-DETR", "0.99957 조합"]
KINDS = ["candy", "button", "coin", "bead", "bean", "snack", "empty"]

files = sorted(p for p in NEG.iterdir() if p.suffix.lower() in (".jpg", ".jpeg", ".png"))
neg = {p.name: ImageOps.exif_transpose(Image.open(p)).convert("RGB") for p in files}
assert neg, "data/robustness/no_pill/ 에 사진을 넣고 다시 실행하세요."
kind = {n: n.split("_")[0] for n in neg}
print(f"알약이 아닌 사진 {len(neg)}장:", {k: sum(v == k for v in kind.values()) for k in KINDS})

t0 = time.time()
neg_pred = {}
for i, (k, img) in enumerate(neg.items(), 1):
    p = predict_all(img)
    p["0.99957 조합"] = combo(p["YOLO"], p["H2"], p["RT-DETR"])
    neg_pred[k] = p
    if i % 50 == 0: free()
free()
print(f"예측 {time.time() - t0:.0f}초\n")

def top_score(n, m):
    return max((r[1] for r in neg_pred[n][m]), default=0)

groups = {"닮은 물건 44": [n for n in neg if kind[n] != "empty"], "빈 배경 20": [n for n in neg if kind[n] == "empty"]}
print("[점수 기준별] 박스가 하나라도 나온 사진 비율 · 최고 점수 중앙값")
for g, ns in groups.items():
    print(f" {g}")
    for m in MODELS:
        top = [top_score(n, m) for n in ns]
        print(f"   {m:14s} ≥0.25 {np.mean([t >= 0.25 for t in top]):5.0%} · ≥0.5 {np.mean([t >= 0.5 for t in top]):5.0%} · "
              f"≥0.75 {np.mean([t >= 0.75 for t in top]):5.0%} · 중앙값 {np.median(top):.2f}")

print("\n[종류별] 점수 0.5 이상 박스가 나온 사진 수 (괄호: 0.25 이상)")
print(f"   {'종류':8s} " + " | ".join(f"{m:>14s}" for m in MODELS))
for k in KINDS:
    ns = [n for n in neg if kind[n] == k]
    cells = [f"{sum(top_score(n, m) >= 0.5 for n in ns)}/{len(ns)} ({sum(top_score(n, m) >= 0.25 for n in ns)})" for m in MODELS]
    print(f"   {k:8s} " + " | ".join(f"{c:>14s}" for c in cells))

print("\n[무엇을 무슨 약으로] 0.99957 조합, 점수 0.5 이상")
for n in sorted(neg_pred):
    hits = [f"K-{c:06d} {s:.2f}" for c, s, *b in neg_pred[n]["0.99957 조합"] if s >= 0.5]
    if hits:
        print(f"   {n}: {', '.join(hits)}")

# 조합이 가장 자신 있게 잘못 잡은 사진 5장 → 발표 그림 후보
FP = OUT / "false_positives"; FP.mkdir(exist_ok=True)
for old in FP.glob("*.png"):
    old.unlink()
worst = sorted(neg_pred, key=lambda n: -top_score(n, "0.99957 조합"))[:5]
for j, n in enumerate(worst):
    img = neg[n].copy(); d = ImageDraw.Draw(img)
    for c, s, *b in neg_pred[n]["0.99957 조합"]:
        if s >= 0.25:
            d.rectangle(b, outline=(230, 0, 0), width=3); d.text((b[0] + 3, b[1] + 3), f"K-{c:06d} {s:.2f}", fill=(230, 0, 0))
    img.save(FP / f"{j}_{Path(n).stem}.png")
print("\n오탐 예시 저장:", worst)
json.dump(neg_pred, open(OUT / "preds" / "no_pill.json", "w"))


# ### 3절 결과 (12/16)
# **1. 알약과 닮은 물건(44장)은 자주 약으로 착각한다**
# - 점수 0.25 이상(대회 후처리 기준) 박스가 나온 사진: YOLO 80% · H2 64% · RT-DETR 75% · 조합 73%
# - **단독 모델은 확신을 갖고 틀림:** 0.75 이상이 YOLO 41% · H2 14% · RT-DETR 14%
# - **앙상블이 오탐 점수를 크게 낮춤:** 조합은 0.75 이상이 2%(1장, coin_05 0.92)뿐. 세 모델이 서로 다른 약으로 잡거나 한 모델만 잡으면 WBF에서 점수가 내려감 → 앙상블은 점수뿐 아니라 오탐을 줄이는 데도 도움
#
# **2. 빈 배경(20장)은 대체로 괜찮다**
# - 조합 기준 0.5 이상 1장(5%): empty_18(손바닥) → K-044199로 3개 (YOLO는 0.94). 손가락 끝을 알약으로 본 것으로 보임
# - 0.25 이상은 YOLO · 조합 30% → 낮은 기준에서는 빈 배경에서도 박스가 나옴
#
# **3. 같은 종류의 물건은 같은 약으로 착각한다** (조합, 0.5 이상)
# - 단추·배지 4장 → 모두 K-012420. button_03은 글씨가 인쇄된 둥근 배지인데 4개 모두 K-012420으로 잡음 → **둥글고 각인·인쇄가 있는 물체 = 알약**으로 배웠을 가능성
# - 동전 4장 → K-020014(마도파정) 3장, K-021771 1장. coin_05는 동전 여러 개를 묶어 큰 박스로 잡음
# - 초콜릿 과자·견과 3장 → 모두 K-013004
# - 콩 2장 → K-033878 · K-023203
# - 구슬·사탕은 조합에서 거의 걸러짐 (각 1장)
#
# **4. 시사점**
# - 대회 설정(점수 0.25 이상 + 없으면 최고점 1개 남김)을 그대로 쓰면 **알약이 없는 64장 모두에 박스가 나옴** → 서비스에서는 다른 설정이 필요
# - 기준을 0.75로 올리고 앙상블을 쓰면 64장 중 1장만 남음. 다만 진짜 알약을 놓칠 수 있으므로 2절(어려운 상황) 결과와 함께 기준을 정해야 함
# - 근본적으로는 "알약이 아닌 것" 사진을 학습에 넣거나(배경 클래스), 알약인지 먼저 판단하는 단계가 필요
#
# **한계:** 인터넷 사진(가로 500px)이라 배경 · 각도 · 크기가 대회 사진과 전혀 다름. 64장이라 비율은 경향 정도로만 볼 것. 그림: `data/robustness/false_positives/`
#
# **덤으로 발견한 것: 360장 정답 라벨 오류**
# - 처음 시도한 "배경만 잘라낸 사진" 4장에서 모델들이 점수 0.6~0.95로 알약을 잡음 → 그림을 보니 **실제 알약이 있는데 그 자리에 정답 박스가 없음** (그림: `data/robustness/label_errors/`)
# - `K-001900-003544-006563-016548_70`: 6563과 16548의 정답 박스가 같은 자리([592, 238, 799, 577])에 겹쳐 있어 왼쪽 아래 알약에는 박스가 없음
# - `K-010224-…-029345_90` · `K-006835-…-043233_90` · `K-006697-…-053384_75`: 정답 박스 4개가 있지만 오른쪽·왼쪽 아래 알약 자리에는 없음
# - 07 11절(같이 틀리는 26박스 중 18개가 라벨 오차)과 같은 종류. 모든 모델에 똑같이 적용되므로 2절의 조건 간 비교에는 영향이 적음

# ## 4. 대표 모델 43번 추가 (12/17)
# - 최종 제출·대표 재현이 **43번**으로 정해짐(#44). 위 1~3절의 "0.99957 조합"은 대표 모델 선정 전 후보였던 **44번**(YOLO + H2 + 이준 RT-DETR, WBF 2:1:0.25)
# - 43번 = YOLO E24·E33 좌표 평균 + H2 WBF 2:1 → 재호님 RT-DETR-L E31로 좌표 10% 보정. 재호님 패키지 `data/ensemble/jaeho/`의 `PillDetector`를 그대로 사용(대회 모드). 이 Mac에서 842장 재추론이 원본과 0.25 이상 3,233개 모두 대응, 최대 1.36px로 확인됨
# - 정답은 2절 조건별 파일의 정답을 그대로 씀 → 같은 시험지에서 44번과 비교
# - 결과는 새 파일에만 저장: `preds/조건_43.json`, `preds/no_pill_43.json`, `results_conditions_43.csv`
# - 실행 순서: 0절 → 1절 → 2-1 → 이 절 (2-2 · 2-3 · 3절은 다시 실행하지 않음)

# In[16]:


# ── 4-1. 대표 모델 43번 불러오기 (재호님 패키지 그대로) ──
import sys
PKG = ROOT / "data/ensemble/jaeho"
assert (PKG / "scripts/predict.py").exists(), "data/ensemble/jaeho 에 재호님 패키지가 있어야 함"
loaded = sys.modules.get("scripts")
if loaded and Path(getattr(loaded, "__file__", "") or ".").resolve().parent != PKG / "scripts":
    raise RuntimeError("다른 scripts 패키지가 이미 로드됨 → 커널 재시작 후 0절부터 다시 실행")
sys.path.insert(0, str(PKG))
from scripts.predict import PillDetector
det43 = PillDetector(device=DEVICE)

def to_rows(rows):
    """재호님 출력 {category_id, score, bbox=(x, y, w, h)} → 08 형식 [코드, 점수, x1, y1, x2, y2]"""
    return [[r["category_id"], r["score"], r["bbox"][0], r["bbox"][1],
             r["bbox"][0] + r["bbox"][2], r["bbox"][1] + r["bbox"][3]] for r in rows]

def pred43(imgs):
    """대회 제출과 같은 방식: 표시 기준 없이 전부, 박스가 없으면 최고 후보 1개 유지"""
    return [to_rows(r) for r in det43.batch(imgs, competition=True)]

print("43번 장치", det43.device)


# In[17]:


# ── 4-2. 조건별 43번 예측 (원본 + 10조건, 끝난 조건은 건너뜀) ──
def run_condition_43(key, batch=4):
    path = OUT / "preds" / f"{key}_43.json"
    if path.exists():
        return json.load(open(path))
    label, fn = CONDS[key]
    t0, preds = time.time(), {}
    for i in range(0, len(names), batch):
        chunk, imgs = names[i:i + batch], []
        for n in chunk:
            img = Image.open(IMG[n]).convert("RGB")
            if fn: img, _ = fn(img, truth_by[n], n)
            imgs.append(img)
        for n, rows in zip(chunk, pred43(imgs)):
            preds[n] = rows
        if (i + batch) % 120 == 0:
            print(f"  {label} {i + batch}/{len(names)} · {time.time() - t0:.0f}초", flush=True); free()
    free()
    data = {"preds": preds, "sec": round(time.time() - t0)}
    json.dump(data, open(path, "w"))
    print(f"{label}: {data['sec']}초")
    return data

for key in CONDS:
    run_condition_43(key)


# In[18]:


# ── 4-3. 44번 조합(기존) vs 43번(대표): 조건별 점수 ──
rows43, base = [], None
print(f"{'조건':12s} | {'44번 조합 (기존)':>24s} | {'43번 (대표)':>24s}   (mAP75-95 [원본 대비] · 찾은 비율)")
for key, (label, _) in CONDS.items():
    d = json.load(open(OUT / "preds" / f"{key}.json"))
    tr = [(n, c, tuple(b)) for n, c, b in d["truth"]]          # 2절과 같은 정답
    P = {"44번 조합": {n: combo(d["preds"]["YOLO"][n], d["preds"]["H2"][n], d["preds"]["RT-DETR"][n]) for n in names},
         "43번": run_condition_43(key)["preds"]}
    res = {m: (score(P[m], tr), found_rate(P[m], tr)) for m in P}
    if key == "orig": base = res
    cells = []
    for m in P:
        s, fr = res[m][0]["전체"], res[m][1]
        diff = f"[{s - base[m][0]['전체']:+.3f}]" if key != "orig" else " " * 8
        cells.append(f"{s:.4f} {diff} {fr:6.1%}")
        rows43.append({"조건": label, "모델": m, "mAP75-95 전체": round(s, 5), "대회": round(res[m][0]["대회"], 5),
                       "AI Hub": round(res[m][0]["AI Hub"], 5), "원본 대비": round(s - base[m][0]["전체"], 5),
                       "찾은 비율": round(fr, 4)})
    print(f"{label:12s} | " + " | ".join(f"{c:>24s}" for c in cells))

o43 = json.load(open(OUT / "preds" / "orig_43.json"))["preds"]
print("\n촬영 각도별 43번:", {k: round(v, 5) for k, v in score(o43, truth, ANGLES).items()})

with open(OUT / "results_conditions_43.csv", "w", newline="", encoding="utf-8-sig") as f:
    w = csv.DictWriter(f, fieldnames=list(rows43[0])); w.writeheader(); w.writerows(rows43)
print("저장:", OUT / "results_conditions_43.csv")


# In[19]:


# ── 4-4. 오탐: 알약이 아닌 사진 64장 (3절을 다시 돌리지 않고 사진만 다시 읽음) ──
NEG = OUT / "no_pill"
files = sorted(p for p in NEG.iterdir() if p.suffix.lower() in (".jpg", ".jpeg", ".png"))
neg = {p.name: ImageOps.exif_transpose(Image.open(p)).convert("RGB") for p in files}
kind = {n: n.split("_")[0] for n in neg}
groups = {"닮은 물건 44": [n for n in neg if kind[n] != "empty"], "빈 배경 20": [n for n in neg if kind[n] == "empty"]}

path = OUT / "preds" / "no_pill_43.json"
if path.exists():
    neg43 = json.load(open(path))
else:
    neg43 = {n: pred43([img])[0] for n, img in neg.items()}   # 사진 크기가 제각각이라 1장씩
    json.dump(neg43, open(path, "w"))
old = json.load(open(OUT / "preds" / "no_pill.json"))
assert set(old) == set(neg43), "3절 사진 목록과 다름"
P = {"44번 조합": {n: old[n]["0.99957 조합"] for n in neg}, "43번": neg43}
top = lambda m, n: max((r[1] for r in P[m][n]), default=0)

print("[점수 기준별] 박스가 하나라도 나온 사진 비율 · 최고 점수 중앙값")
for g, ns in groups.items():
    print(f" {g}")
    for m in P:
        t = [top(m, n) for n in ns]
        print(f"   {m:8s} ≥0.25 {np.mean([x >= 0.25 for x in t]):5.0%} · ≥0.5 {np.mean([x >= 0.5 for x in t]):5.0%} · "
              f"≥0.75 {np.mean([x >= 0.75 for x in t]):5.0%} · 중앙값 {np.median(t):.2f}")

print("\n[43번이 0.5 이상으로 잡은 것]")
for n in sorted(neg43):
    hits = [f"K-{c:06d} {s:.2f}" for c, s, *b in neg43[n] if s >= 0.5]
    if hits: print(f"   {n}: {', '.join(hits)}")


# ### 4절 결과 (12/17) · 대표 모델 43번
# **조건별 점수** (360장, mAP75-95 · 원본 대비 · 찾은 비율)
#
# | 조건 | 43번 | 원본 대비 | 찾은 비율 |
# |---|---|---|---|
# | 원본 | 0.9826 (대회 44장 0.9934) | | 98.5% |
# | 작게 0.6 | 0.9587 | −0.024 | 97.6% |
# | 작게 0.4 | 0.8383 | **−0.144** | 86.9% |
# | 가림 20% | 0.4300 | **−0.553** | 98.5% |
# | 가림 40% | 0.0350 | **−0.948** | 97.0% |
# | 어둡게 0.5 | 0.9813 | −0.001 | 98.6% |
# | 밝게 1.6 | 0.9644 | −0.018 | 94.5% |
# | 흐림 r2 | 0.9768 | −0.006 | 98.1% |
# | 흐림 r4 | 0.9508 | −0.032 | 96.5% |
# | 노이즈 σ15 | 0.9525 | −0.030 | 96.2% |
# | 회전 90° | 0.7519 | **−0.231** | 94.3% |
#
# **촬영 각도별** (AI Hub 316장): 70° 0.97733 · 75° 0.98774 · 90° 0.98663 → 가장 비스듬한 70°가 가장 낮음
#
# 1. **가림: 찾기는 하는데 박스가 짧음.** 점수는 0.43 · 0.04로 크게 떨어지지만 찾은 비율은 97~98% 그대로 → 종류는 맞히고 보이는 부분만 박스로 그림 (위치 문제)
# 2. **회전 90°에 약함** (−0.231). 학습 사진이 모두 같은 방향이라 각인 방향이 바뀌면 헷갈림
# 3. **아주 작게(0.4) 찍히면 크게 떨어짐** (−0.144, 찾은 비율 86.9%). 0.6까지는 −0.024로 버팀
# 4. **어둡게 · 약한 흐림은 거의 영향 없음**, 밝게 · 강한 흐림 · 노이즈는 −0.02~−0.03
#
# **오탐** (알약이 아닌 사진 64장, 사진마다 가장 높은 점수 기준)
# - 닮은 물건 44장: 0.25 이상 77% · 0.5 이상 41% · **0.75 이상 5%(2장: coin_05 1.00 · button_03 0.81)** · 중앙값 0.38
# - 빈 배경 20장: 0.25 이상 25% · 0.5 이상 5%(empty_18 손바닥) · 0.75 이상 0%
# - 같은 종류는 같은 약으로 착각: 단추 4장 → K-012420, 동전 → K-020014, 과자 3장 → K-013004, 콩 → K-033878 · K-023203, 손바닥 → K-044199
# - 대회 설정(0.25 이상 + 박스가 없으면 최고 후보 1개)을 그대로 쓰면 알약이 없는 사진에도 박스가 나옴 → 서비스에서는 점수 기준을 올리거나 "알약이 아닌 것"을 거르는 단계가 필요
#
# **한계:** 합성 변형과 인터넷 사진. 360장 중 316장은 같은 스튜디오 조건의 AI Hub 사진

# ## 5. 발표 그림 (slide13, 대표 모델 43번 기준)
# - 4절 결과로 slide13 그림 4개를 43번 기준으로 다시 그림 → `data/slide_figures/` 에 `_43번` 붙은 이름으로 저장
# - 어려운 조건 예시 · 조건별 점수 · 촬영 각도 · 오탐 예시
# - 예시 그림 제목의 점수는 그 사진 한 장이 아니라 **360장 전체**의 43번 점수 (슬라이드에 표시)

# In[20]:


# ── 5-1. 발표 그림 준비 (43번 결과 읽기 · 글꼴 · 색) ──
import matplotlib.pyplot as plt
from matplotlib import font_manager
from PIL import ImageFont
FIG = ROOT / "data/slide_figures"
FONT_PATH = "/System/Library/Fonts/AppleSDGothicNeo.ttc"       # 맥 기본 한글 글꼴
font_manager.fontManager.addfont(FONT_PATH)
plt.rcParams.update({"font.family": font_manager.FontProperties(fname=FONT_PATH).get_name(),
    "axes.unicode_minus": False, "font.size": 13, "axes.spines.top": False, "axes.spines.right": False,
    "axes.edgecolor": "#999999", "xtick.color": "#666666", "ytick.color": "#666666",
    "axes.grid": True, "grid.color": "#e6e6e6", "axes.axisbelow": True,
    "savefig.dpi": 200, "savefig.bbox": "tight", "savefig.facecolor": "white"})
C43 = "#f2a600"                                                  # 앙상블 색 (다른 발표 그림과 같게)
r43 = [r for r in csv.DictReader(open(OUT / "results_conditions_43.csv", encoding="utf-8-sig")) if r["모델"] == "43번"]
S43 = {r["조건"]: float(r["mAP75-95 전체"]) for r in r43}      # 조건 → 점수
F43 = {r["조건"]: float(r["찾은 비율"]) for r in r43}          # 조건 → 찾은 비율
print({k: round(v, 3) for k, v in S43.items()})


# In[ ]:


# ── 5-2. 어려운 조건 예시: 대회 사진 1장 · 6조건 (제목 점수 = 43번 360장 전체 점수) ──
SHOW = ["orig", "small40", "occ20", "bright160", "blur4", "rot90"]
n = sorted(comp)[0]
font = ImageFont.truetype(FONT_PATH, 40)
TILE = 500
grid = Image.new("RGB", (TILE * 3, (TILE + 60) * 2), "white")
for i, key in enumerate(SHOW):
    label, fn = CONDS[key]
    img, boxes = Image.open(IMG[n]).convert("RGB"), truth_by[n]
    if fn: img, boxes = fn(img, boxes, n)
    d = ImageDraw.Draw(img)
    for c, b in boxes:
        d.rectangle(b, outline=(0, 200, 0), width=8)             # 초록 = 정답 박스
    img.thumbnail((TILE, TILE))
    tile = Image.new("RGB", (TILE, TILE + 60), "white")
    tile.paste(img, ((TILE - img.width) // 2, 60 + (TILE - img.height) // 2))
    ImageDraw.Draw(tile).text((TILE // 2, 30), f"{label} · {S43[label]:.3f}", fill=(0, 0, 0), font=font, anchor="mm")
    grid.paste(tile, ((i % 3) * TILE, (i // 3) * (TILE + 60)))
grid.save(FIG / "slide13_어려운조건예시_43번.png")
grid


# In[26]:


# ── 5-3. 조건별 점수: 막대 = mAP75-95, 점 = 찾은 비율 (가림은 찾기는 하는데 박스가 짧음) ──
conds = list(S43)
xs = list(range(len(conds)))
fig, ax = plt.subplots(figsize=(15, 6))
ax.bar(xs, [S43[c] for c in conds], width=0.6, color=C43, label="mAP75-95 (박스까지 정확한가)")
ax.plot(xs, [F43[c] for c in conds], "o", color="#191919", ms=8, label="찾은 비율 (종류 맞고 IoU 0.5 이상)")
for i, c in enumerate(conds):
    s = S43[c]
    if s > 0.15:
        ax.text(i, s - 0.03, f"{s:.2f}", ha="center", va="top", fontsize=11, color="#191919")
    else:
        ax.text(i, s + 0.02, f"{s:.2f}", ha="center", va="bottom", fontsize=11, color="#191919")
ax.set_xticks(xs, [c.replace(" ", "\n", 1) for c in conds])
ax.set_ylim(0, 1.08); ax.set_ylabel("공통 360장"); ax.grid(axis="x", visible=False)
ax.legend(ncol=2, frameon=False, loc="upper center", bbox_to_anchor=(0.5, 1.12))
ax.set_title("대표 모델 43번: 가림·회전·아주 작게에서 크게 떨어짐", loc="left", fontsize=15, pad=40)
fig.savefig(FIG / "slide13_조건별점수_43번.png"); plt.show()


# In[23]:


# ── 5-4. 촬영 각도 (AI Hub 316장을 카메라 각도로 나눔) ──
o43 = json.load(open(OUT / "preds" / "orig_43.json"))["preds"]
ang = score(o43, truth, ANGLES)
keys = list(ANGLES)
fig, ax = plt.subplots(figsize=(8, 5.5))
ax.plot(range(3), [ang[k] for k in keys], "-o", color=C43, lw=2.5, ms=9)
for i, k in enumerate(keys):
    ax.text(i, ang[k] + 0.0008, f"{ang[k]:.3f}", ha="center", fontsize=12)
ax.set_xticks(range(3), [f"{k}\n({len(ANGLES[k])}장)" for k in keys])
ax.set_xlim(-0.4, 2.4); ax.set_ylim(0.970, 0.995)
ax.set_ylabel("mAP75-95"); ax.set_xlabel("카메라 각도 (70° 비스듬 · 90° 바로 위)")
ax.set_title("대표 모델 43번 · 촬영 각도: 가장 비스듬한 70°에서 가장 낮음", loc="left", fontsize=14)
fig.savefig(FIG / "slide13_촬영각도별점수_43번.png"); plt.show()


# In[ ]:


# ── 5-5. 오탐 예시: 빨강 = 43번이 점수 0.25 이상으로 알약이라고 한 박스 ──
picks = [("button_03.jpg", "단추"), ("coin_05.jpg", "동전"), ("bean_01.jpg", "콩")]
neg43 = json.load(open(OUT / "preds" / "no_pill_43.json"))
f_box, f_big, f_small = (ImageFont.truetype(FONT_PATH, k) for k in (18, 30, 24))
W = 600
tiles = []
for f, name in picks:
    im = ImageOps.exif_transpose(Image.open(OUT / "no_pill" / f)).convert("RGB")
    k = W / im.width
    im = im.resize((W, round(im.height * k)), Image.LANCZOS)
    d = ImageDraw.Draw(im)
    for c, s, *b in neg43[f]:
        if s >= 0.25:
            b = [v * k for v in b]
            d.rectangle(b, outline=(230, 0, 0), width=3)
            label = f"K-{c:06d} {s:.2f}"
            tw, th = d.textbbox((0, 0), label, font=f_box)[2:]
            x = min(max(b[0], 0), im.width - tw - 6)          # 오른쪽 끝에서 잘리지 않게
            y = max(b[1] - th - 6, 0)                        # 박스 바로 위, 위로 넘치면 사진 안쪽
            d.rectangle([x, y, x + tw + 6, y + th + 4], fill=(255, 255, 255))
            d.text((x + 3, y + 1), label, fill=(200, 0, 0), font=f_box)
    tiles.append((im, name))
H = max(t.height for t, _ in tiles)
fp = Image.new("RGB", (W * 3 + 40, H + 150), "white")
d = ImageDraw.Draw(fp)
for j, (im, name) in enumerate(tiles):
    x = j * (W + 20)
    d.text((x + W // 2, 30), name, fill=(25, 25, 25), font=f_big, anchor="mm")
    fp.paste(im, (x, 60 + (H - im.height) // 2))
d.text((16, H + 80), "빨강 = 대표 모델 43번이 점수 0.25 이상으로 알약이라고 한 박스 (약 코드 · 점수)", fill=(25, 25, 25), font=f_big)
d.text((16, H + 118), "사진: 인터넷 무료 이미지 (슬라이드에 출처 표기)", fill=(102, 102, 102), font=f_small)
fp.save(FIG / "slide13_오탐예시_43번.png")
fp
