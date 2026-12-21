#!/usr/bin/env python
# coding: utf-8

# # 05 · test에 56종 외 알약이 있는가
#
# **왜:** 로컬은 0.98인데 Kaggle은 0.75.
# 03·04에서 다른 원인(과적합, 클래스 혼동, 박스 기준 차이, max_det, 라벨 오류)은 모두 아니거나 영향이 작았음.
# 남은 가능성: **test에 우리 모델이 모르는 알약(56종 외)이 있다.**
# - 대회 학습 데이터는 56종이지만, test도 56종이라는 보장은 없음 (외부 데이터 사용이 허용된 대회)
# - AI Hub 허용 데이터에는 116종이 있음 (56종 중 54종 + 56종 외 62종)
# - 0.75 ÷ 0.98 ≈ 0.76 → test 알약의 약 1/4이 모르는 알약이면 점수 차이가 설명됨
#
# **방법:** 0.74832 모델(56종)로 test를 예측 → 박스가 없거나 신뢰도가 낮은 알약이 있는지 확인.
# test는 진단용으로만 보고, 제출 파일을 손으로 고치는 데 쓰지 않음.
#
# **판단:** 모르는 알약이 있으면 → 56종 외 알약을 지우지 말고 클래스로 학습 (118종)

# In[1]:


# ── 1. 0.74832 모델로 test 842장 예측 → 높은 점수 박스가 적은 사진 24장 그리기 ──
import random, cv2, matplotlib.pyplot as plt
from pathlib import Path
from collections import Counter
from ultralytics import YOLO

plt.rcParams["font.family"] = "AppleGothic"
ROOT = Path("..").resolve()
TEST = ROOT / "data/raw/test_images"
OUT = ROOT / "data/runs/diag_test_unknown"
OUT.mkdir(parents=True, exist_ok=True)
model = YOLO(str(ROOT / "data/runs/june_overnight_aihub_masked_s/weights/last.pt"))   # 0.74832 모델

imgs = sorted(TEST.glob("*.png"))
res = {}                                                     # 사진 → [(x1, y1, x2, y2, 점수)]
for k, p in enumerate(imgs, 1):
    r = model.predict(str(p), imgsz=960, conf=0.05, max_det=20, verbose=False)[0]
    res[p] = [(*b, s) for b, s in zip(r.boxes.xyxy.tolist(), r.boxes.conf.tolist())]
    if k % 200 == 0:
        print(f"   {k}/{len(imgs)}")

hi = {p: [b for b in v if b[4] >= 0.5] for p, v in res.items()}
print("점수 0.5 이상 박스 수별 사진 수:", dict(sorted(Counter(len(v) for v in hi.values()).items())))

# 박스가 2~3개뿐인 사진에서 24장 무작위 (시드 고정)
few = [p for p, v in hi.items() if len(v) <= 3]
random.seed(42)
pick = random.sample(few, min(24, len(few)))

fig, axes = plt.subplots(4, 6, figsize=(24, 22))
for ax, p in zip(axes.ravel(), pick):
    img = cv2.cvtColor(cv2.imread(str(p)), cv2.COLOR_BGR2RGB)
    for x1, y1, x2, y2, s in res[p]:
        color = (0, 200, 0) if s >= 0.5 else (255, 160, 0)  # 초록 = 0.5 이상, 주황 = 0.05~0.5 (자신 없는 박스)
        cv2.rectangle(img, (int(x1), int(y1)), (int(x2), int(y2)), color, 6)
    ax.imshow(img)
    ax.set_title(f"{p.name} | 초록 {len(hi[p])}개", fontsize=10)
    ax.axis("off")
plt.tight_layout()
plt.savefig(OUT / "few_boxes24.png", dpi=60)
plt.show()


# ## 2. test 전체에서 모르는 알약 세기 (자동)
#
# 1번 24장은 "박스가 적은 사진"에서만 뽑은 예시라 비율을 일반화할 수 없음 → 842장 전체를 자동으로 셈.
#
# **방법:** 배경(단색)과 다른 영역을 **알약 덩어리**로 찾음 → 덩어리마다 모델 박스와 겹치는지 비교
# - 초록(신뢰도 ≥ 0.5)과 겹침 → 아는 알약
# - 주황(0.05~0.5)만 겹침 → 모르는 알약일 가능성 (비슷한 알약으로 착각)
# - 아무 박스도 안 겹침 → 모르는 알약 (못 찾음)
#
# **검증:** 자동 세기도 틀릴 수 있음(그림자, 붙은 알약) → "모르는 알약"으로 분류된 것 24개를 그림으로 확인
# **비교 기준:** 0.75 ÷ 0.98 ≈ 0.76 → 모르는 알약이 약 24%면 점수 차이가 설명됨

# In[2]:


# ── 2. 842장 전체: 알약 덩어리 찾기 → 모델 박스와 비교 → 모르는 알약 비율 ──
import cv2, numpy as np, pandas as pd, matplotlib.pyplot as plt
from pathlib import Path
from ultralytics import YOLO

plt.rcParams["font.family"] = "AppleGothic"
ROOT = Path("..").resolve()
TEST = ROOT / "data/raw/test_images"
OUT = ROOT / "data/runs/diag_test_unknown"
imgs = sorted(TEST.glob("*.png"))

# 1번 셀의 예측(res)이 없으면 다시 예측
if "res" not in globals() or len(res) != len(imgs):
    model = YOLO(str(ROOT / "data/runs/june_overnight_aihub_masked_s/weights/last.pt"))
    res = {}
    for p in imgs:
        r = model.predict(str(p), imgsz=960, conf=0.05, max_det=20, verbose=False)[0]
        res[p] = [(*b, s) for b, s in zip(r.boxes.xyxy.tolist(), r.boxes.conf.tolist())]
    print("예측 다시 함")

def find_pills(img, min_area=2500, diff_thr=20):
    """배경과 색이 다른 덩어리를 알약 후보로 찾음 → [(x1, y1, x2, y2, 윤곽)]"""
    H, W = img.shape[:2]
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB).astype(np.float32)
    small = cv2.resize(img, (W // 4, H // 4))
    bg = cv2.medianBlur(small, 61)                                  # 알약보다 큰 창으로 거르면 배경만 남음
    bg = cv2.cvtColor(cv2.resize(bg, (W, H)), cv2.COLOR_BGR2LAB).astype(np.float32)
    diff = np.linalg.norm(lab - bg, axis=2)                         # 배경과의 색 차이
    mask = (diff > diff_thr).astype(np.uint8) * 255
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((7, 7), np.uint8))
    cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    out = []
    for c in cnts:
        x, y, w, h = cv2.boundingRect(c)
        if cv2.contourArea(c) < min_area or w * h > 0.25 * W * H:     # 먼지·너무 큰 영역 제외
            continue
        if x <= 2 or y <= 2 or x + w >= W - 2 or y + h >= H - 2:      # 테두리에 닿는 것 제외 (어두운 모서리)
            continue
        out.append((x, y, x + w, y + h, c))
    return out

def overlap(a, b):
    """두 박스가 겹친 넓이 ÷ 작은 박스 넓이"""
    iw = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    ih = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    small = min((a[2] - a[0]) * (a[3] - a[1]), (b[2] - b[0]) * (b[3] - b[1]))
    return iw * ih / small if small > 0 else 0

rows = []
for p in imgs:
    img = cv2.imread(str(p))
    for x1, y1, x2, y2, c in find_pills(img):
        confs = [b[4] for b in res[p] if overlap((x1, y1, x2, y2), b[:4]) >= 0.5]
        best = max(confs, default=0)
        kind = "초록 (아는 알약)" if best >= 0.5 else ("주황 (착각 가능)" if best > 0 else "박스 없음 (못 찾음)")
        rows.append({"file": p.name, "x1": x1, "y1": y1, "x2": x2, "y2": y2, "best_conf": round(best, 3), "kind": kind})
df = pd.DataFrame(rows)
df.to_csv(OUT / "test_blobs.csv", index=False, encoding="utf-8-sig")

# ── 결과 ──
n = len(df)
print(f"알약 덩어리 {n}개 / 사진 {df['file'].nunique()}장 (사진당 평균 {n / df['file'].nunique():.2f}개)")
print("사진당 덩어리 수:", df.groupby("file").size().value_counts().sort_index().to_dict())
print()
for k, v in df["kind"].value_counts().items():
    print(f"   {k}: {v}개 ({v / n:.1%})")
unk = df[df["kind"] != "초록 (아는 알약)"]
print(f"\n모르는 알약 후보(주황 + 박스 없음): {len(unk)}개 ({len(unk) / n:.1%}) / 해당 사진 {unk['file'].nunique()}장")
print("1번에서 눈으로 찾은 것:", df[df["file"].isin(["1272.png", "896.png"])][["file", "best_conf", "kind"]].to_string(index=False))

# ── 검증용: 모르는 알약 후보 24개 그림 (빨강 = 덩어리, 초록/주황 = 모델 박스) ──
show = unk.sample(min(24, len(unk)), random_state=42)
fig, axes = plt.subplots(4, 6, figsize=(24, 17))
for ax in axes.ravel():
    ax.axis("off")
for ax, (_, r) in zip(axes.ravel(), show.iterrows()):
    img = cv2.cvtColor(cv2.imread(str(TEST / r["file"])), cv2.COLOR_BGR2RGB)
    for x1, y1, x2, y2, s in res[TEST / r["file"]]:
        cv2.rectangle(img, (int(x1), int(y1)), (int(x2), int(y2)), (0, 200, 0) if s >= 0.5 else (255, 160, 0), 5)
    cv2.rectangle(img, (r["x1"], r["y1"]), (r["x2"], r["y2"]), (230, 0, 0), 4)
    x0, y0 = max(0, r["x1"] - 150), max(0, r["y1"] - 150)
    x1, y1 = min(img.shape[1], r["x2"] + 150), min(img.shape[0], r["y2"] + 150)
    ax.imshow(img[y0:y1, x0:x1])
    ax.set_title(f"{r['file']} | {r['kind'][:5]} | {r['best_conf']:.2f}", fontsize=10)
plt.tight_layout()
plt.savefig(OUT / "unknown24.png", dpi=60)
plt.show()


# ### 2번 결과
# - 알약 덩어리 3,755개 중 모르는 알약 후보 220개(5.9%) / 162장. 눈으로 찾은 1272·896.png도 "박스 없음"으로 일치
# - 후보 24개 그림: 모두 진짜 알약. 같은 알약이 반복됨 (C77 10, 빨간 긴 알약 4, PE 3, Hanmi 2, K50 2, A43 1) → 최소 6종
# - **채점은 클래스별 AP의 평균** (scripts/evaluate.py) → 모르는 클래스는 알약이 몇 개든 AP 0으로 한 칸 차지
#   - 0.98 × 아는 클래스 / 전체 클래스 = 0.75 → 모르는 클래스 약 23% (56종 기준 약 17종)
# - 한계: 알약 하나를 조각으로 세기도 함(평균 4.46개), 자신 있게 착각한 알약은 못 잡음
# - **결론: test에 56종 외 알약이 여러 종류 있음 → 118종(56 + AI Hub 62)으로 학습**
