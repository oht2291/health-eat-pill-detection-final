#!/usr/bin/env python
# coding: utf-8

# # 01 · 대회 데이터 실험 (224장)
#
# **원본:** `Exp01_june_.ipynb` 셀 0~14 (출력 그대로 복사)
#
# ## 이 파일에 있는 것
# | 섹션 | 내용 | 결론 |
# |---|---|---|
# | 0. 준비 | 팀 평가 코드, 검증 44장 | 기준: baseline09 (11n · 640) |
# | 실험 1 | 희소 클래스 재샘플링 | mAP@0.95 +1.55%p → **채택** |
# | 참고 | 헷갈리는 알약 조각 비교 그림 | `data/compare_crops.png` |
# | 실험 2 | 해상도 640 → 960 | 제출 필터 mAP +1.50%p → **채택** |
# | 실험 3 | 모델 11n → 11s | 22에포크 이후 0.97~0.98 수렴 → **채택** |
# | 최종 | 11s · 960 · 재샘플링 · 224장 전체 | **Kaggle 0.68211** (`june_final_full_s`) |
#
# ## 최종 결론
# - 대회 데이터만으로는 **재샘플링 + 960 + YOLO11s** 조합이 가장 좋았고, Kaggle 0.68211.
# - 이 모델(`june_final_full_s`)은 AI Hub를 본 적 없는 **대회 기준 모델**이라, AI Hub 라벨 검사 기준으로 씁니다.
# - 다음 단계 → `02_aihub_data_pipeline.ipynb`

# ## 0. 준비
#
# 팀 평가 코드 불러오기, 검증 44장·정답 147개 세팅. 기준 모델은 baseline09 `best.pt`.

# In[10]:


import sys                          # 팀 scripts 폴더를 import 경로에 추가
import os                           # 하드 링크 만들기
import json                         # 팀 라벨·클래스 매핑 읽기
import math                         # 반복 횟수 올림 계산
from pathlib import Path            # 경로 다루기
from statistics import mean         # IoU 기준별 점수 평균
from collections import Counter     # 클래스별 개수 세기
from ultralytics import YOLO        # YOLO 학습·예측

# ── 경로 (노트북은 june/ 폴더 → 저장소 루트는 한 단계 위. 절대 경로로 변환) ──
ROOT = Path("..").resolve()
TEAM = ROOT / "data/processed/team_baseline"            # 팀 공통 COCO 라벨
BASE = ROOT / "data/processed/team_baseline_yolo"       # 팀 공통 YOLO 데이터 (수정 안 함)
RAW_IMG = ROOT / "data/raw/train_images"                # 원본 이미지 (검증 이미지도 여기)
RUNS = ROOT / "data/runs"                               # 학습 결과 폴더 (git 제외)
BEST_BASE = RUNS / "june_baseline09/weights/best.pt"    # 기준 모델 (09번 재현)

assert (BASE / "data.yaml").exists(), "팀 YOLO 데이터 없음 → scripts/make_yolo.py 실행"
assert BEST_BASE.exists(), f"기준 모델 없음: {BEST_BASE}"

# ── 팀 평가 코드 함수 (scripts/evaluate.py, 수정하지 않음) ──
sys.path.insert(0, str(ROOT / "scripts"))
from evaluate import evaluate, load_validation, checked_box
validation, valid_cids, truth = load_validation(TEAM)   # 검증 44장, 정답 박스 147개

# ── 클래스 순번(0~55) → 원래 알약 ID (make_yolo.py가 만든 매핑) ──
class_map = json.loads((BASE / "class_map.json").read_text())
idx_to_cid = {int(k): v for k, v in class_map.items()}

def score_exp(weights, conf=0.001, max_det=300, iou=0.7):
    """weights 모델로 검증 44장을 예측해 팀 평가 코드로 채점한다.
    반환: (로컬 mAP = IoU 0.75~0.95 평균, mAP@0.95)"""
    m = YOLO(weights)
    preds = []
    for img_id, info in validation.items():
        # 파일 경로로 넘김 (정규화 확인 결론: 직접 RGB 변환·/255 하지 않음)
        r = m.predict(str(RAW_IMG / info["file_name"]), imgsz=640, conf=conf,
                      iou=iou, max_det=max_det, device="mps", verbose=False)[0]
        W, H = info["width"], info["height"]
        for (x1, y1, x2, y2), k, s in zip(r.boxes.xyxy.tolist(), r.boxes.cls.tolist(), r.boxes.conf.tolist()):
            x1, x2, y1, y2 = max(0, x1), min(W, x2), max(0, y1), min(H, y2)   # 이미지 밖 부분 자르기
            if x2 <= x1 or y2 <= y1:
                continue
            preds.append((img_id, idx_to_cid[int(k)], s,
                          checked_box([x1, y1, x2 - x1, y2 - y1], info)))    # COCO xywh → 팀 검사
    ap = evaluate(truth, preds)
    return mean(ap.values()), ap[0.95]

def score_all(weights):
    """세 가지 점수를 한 번에: 로컬 mAP, mAP@0.95, 제출 필터 mAP(사진당 최대 4개)"""
    local, at95 = score_exp(weights, max_det=300)
    sub, _ = score_exp(weights, max_det=4)
    return {"로컬 mAP": local, "mAP@0.95": at95, "제출 필터 mAP": sub}

# ── 기준 점수 (june_baseline09 재현 결과. 다시 계산하지 않고 기록값 사용) ──
BASE_SCORES = {"로컬 mAP": 0.95228, "mAP@0.95": 0.85842, "제출 필터 mAP": 0.93768}

def compare(name, scores):
    """기준과 실험 점수를 표로 출력"""
    print(f"{'':14s} {'기준':>9s} {name:>9s} {'차이':>9s}")
    for k in BASE_SCORES:
        d = scores[k] - BASE_SCORES[k]
        print(f"{k:14s} {BASE_SCORES[k]:9.5f} {scores[k]:9.5f} {d * 100:+8.2f}%p")

print("준비 완료 | 검증", len(validation), "장 | 정답", len(truth), "개 | 기준 모델:", BEST_BASE.name)


# ## 실험 1 · 희소 클래스 재샘플링

# ### 1-1. 재샘플링 데이터 만들기
#
# 희소 클래스가 든 사진을 최대 3배 복제 (목표: 클래스당 9장).
#
# **결과:** 180장 → 291장, 3개 이하 클래스 19개 → 0개, 에포크 50 → 31 (전체 학습량 동일).

# In[11]:


EXP = ROOT / "data/processed/exp_resample"      # 재샘플링 실험 데이터 (새로 만듦, git 제외)
TARGET = 9          # 희소 클래스가 학습에서 최소 이만큼은 보이도록 (3개 → 9개)
MAX_REPEAT = 3      # 한 사진을 최대 몇 배까지 늘릴지 (같은 사진 과다 반복 방지)

def read_label_classes(txt):
    """YOLO 라벨 파일에서 클래스 순번 목록을 읽는다."""
    return [int(line.split()[0]) for line in txt.read_text().splitlines() if line.strip()]

def link(src, dst):
    """src를 dst로 하드 링크 (용량 추가 없음, 이미 있으면 건너뜀)"""
    dst.parent.mkdir(parents=True, exist_ok=True)
    if not dst.exists():
        os.link(src, dst)

# ── ① 학습 사진별 클래스, 전체 클래스별 박스 수 ──
img_classes = {t.stem: read_label_classes(t) for t in sorted((BASE / "labels/train").glob("*.txt"))}
cls_count = Counter(c for cs in img_classes.values() for c in cs)

# ── ② 사진별 반복 횟수: 사진 속 가장 희소한 클래스 기준 ──
# 학습에 3개뿐인 클래스가 든 사진 → ceil(9/3)=3배 / 흔한 클래스만 있는 사진 → 1배
repeat = {stem: min(MAX_REPEAT, max(math.ceil(TARGET / cls_count[c]) for c in cs)) if cs else 1
          for stem, cs in img_classes.items()}

# ── ③ 학습 데이터: 원본 + 복제본(_rs1, _rs2 ...)을 하드 링크로 ──
for stem, k in repeat.items():
    for i in range(k):
        suffix = "" if i == 0 else f"_rs{i}"
        link(BASE / "images/train" / f"{stem}.png", EXP / "images/train" / f"{stem}{suffix}.png")
        link(BASE / "labels/train" / f"{stem}.txt", EXP / "labels/train" / f"{stem}{suffix}.txt")

# ── ④ 검증 데이터: 그대로 (비교 기준이므로 늘리지 않음) ──
for img in (BASE / "images/val").glob("*.png"):
    link(img, EXP / "images/val" / img.name)
    link(BASE / "labels/val" / f"{img.stem}.txt", EXP / "labels/val" / f"{img.stem}.txt")

# ── ⑤ data.yaml: 팀 것을 복사하고 path만 바꿈 (클래스 순서 동일) ──
lines = (BASE / "data.yaml").read_text(encoding="utf-8").splitlines()
lines[0] = f'path: "{EXP}"'
(EXP / "data.yaml").write_text("\n".join(lines) + "\n", encoding="utf-8")

# ── ⑥ 확인 ──
n_train = sum(repeat.values())
RS_EPOCHS = round(50 * 180 / n_train)          # 전체 학습량(사진 수 × 에포크)을 기준과 같게
new_count = Counter()
for stem, k in repeat.items():
    for c in img_classes[stem]:
        new_count[c] += k

print(f"학습 사진: 180장 → {n_train}장 (반복된 원본 {sum(k > 1 for k in repeat.values())}장)")
print(f"에포크: 50 → {RS_EPOCHS} (전체 학습량 기준과 동일)")
print(f"학습 3개 이하 클래스: {sum(v <= 3 for v in cls_count.values())}개 → {sum(v <= 3 for v in new_count.values())}개")
print(f"가장 적은 클래스 박스 수: {min(cls_count.values())}개 → {min(new_count.values())}개")


# ### 1-2. 학습 (11n · 640)
#
# 결과 폴더: `data/runs/june_resample`

# In[12]:


RS_NAME = "june_resample"                       # 실험 이름 = 결과 폴더 이름
assert not (RUNS / RS_NAME).exists(), f"이미 같은 이름의 결과가 있음: {RUNS / RS_NAME}"

model_rs = YOLO("yolo11n.pt")                   # 기준과 같은 사전학습 가중치에서 시작

# 기준과 비교해 바뀐 것: data(재샘플링), epochs(학습량 맞춤) 두 가지뿐
model_rs.train(
    data=str(EXP / "data.yaml"),   # ← 재샘플링 데이터 (291장)
    epochs=RS_EPOCHS,              # ← 31 (291장 × 31 ≈ 180장 × 50)
    imgsz=640,
    seed=42,
    deterministic=True,
    fliplr=0.0,
    device="mps",
    project=str(RUNS),
    name=RS_NAME,
)

BEST_RS = RUNS / RS_NAME / "weights/best.pt"
print("best 가중치:", BEST_RS, "| 존재:", BEST_RS.exists())


# ### 1-3. 기준과 비교
#
# **결론:** 로컬 mAP −0.08%p, **mAP@0.95 +1.55%p**, 제출 필터 −0.37%p → 엄격한 기준에서 좋아져 **채택**.

# In[18]:


# ── ① 전체 점수 비교 ──
rs_scores = score_all(BEST_RS)
compare("재샘플링", rs_scores)

# ── ② 클래스별 점수: 검증에 있는 희소 클래스 + 혼동이 많던 크레스토정 ──
names = {c["id"]: c["name"] for c in
         json.loads((TEAM / "validation_annotations.json").read_text(encoding="utf-8"))["categories"]}
name_to_id = {v: k for k, v in names.items()}

def val_preds(weights, max_det=4):
    """검증 44장 예측을 팀 평가 형식으로 돌려준다 (제출 필터 조건)."""
    m = YOLO(weights)
    preds = []
    for img_id, info in validation.items():
        r = m.predict(str(RAW_IMG / info["file_name"]), imgsz=640, conf=0.001,
                      iou=0.7, max_det=max_det, device="mps", verbose=False)[0]
        W, H = info["width"], info["height"]
        for (x1, y1, x2, y2), k, s in zip(r.boxes.xyxy.tolist(), r.boxes.cls.tolist(), r.boxes.conf.tolist()):
            x1, x2, y1, y2 = max(0, x1), min(W, x2), max(0, y1), min(H, y2)
            if x2 <= x1 or y2 <= y1:
                continue
            preds.append((img_id, idx_to_cid[int(k)], s, checked_box([x1, y1, x2 - x1, y2 - y1], info)))
    return preds

def class_ap(preds, cid):
    """한 클래스만 남겨 팀 평가 코드로 채점 (IoU 0.75~0.95 평균)"""
    t = [x for x in truth if x[1] == cid]
    p = [x for x in preds if x[1] == cid]
    return mean(evaluate(t, p).values())

base_p, rs_p = val_preds(BEST_BASE), val_preds(BEST_RS)
print(f"\n{'클래스 (제출 필터 조건)':30s} {'기준':>7s} {'재샘플링':>8s} {'차이':>8s}")
for n in ["노바스크정 5mg", "트라젠타정(리나글립틴)", "크레스토정 20mg"]:
    cid = name_to_id[n]
    b, r = class_ap(base_p, cid), class_ap(rs_p, cid)
    print(f"{n:30s} {b:7.3f} {r:8.3f} {(r - b) * 100:+7.1f}%p")


# ## 참고 · 헷갈리는 알약 조각 비교
#
# 비슷하게 생긴 알약(크레스토, 에스원엠프, 플라빅스, 자누비아) 조각을 나란히 그림.

# In[19]:


import numpy as np                              # 조각의 평균 색 계산
import matplotlib.pyplot as plt                 # 그림
from PIL import Image                           # 이미지 열기·자르기
plt.rcParams["font.family"] = "AppleGothic"     # 한글 알약 이름
plt.rcParams["axes.unicode_minus"] = False

# 비교할 알약: 크레스토정과, 크레스토정을 착각했던 알약들
COMPARE = ["크레스토정 20mg", "에스원엠프정 20mg", "플라빅스정 75mg", "자누비아정 50mg"]
N_PER = 6                                       # 알약마다 보여 줄 조각 수

# ── 학습+검증 정답 박스에서 알약별 조각 위치 모으기 ──
crops = {n: [] for n in COMPARE}
for json_name in ["train_annotations.json", "validation_annotations.json"]:
    d = json.loads((TEAM / json_name).read_text(encoding="utf-8"))
    files = {im["id"]: im["file_name"] for im in d["images"]}
    for a in d["annotations"]:
        n = names[a["category_id"]]
        if n in crops and len(crops[n]) < N_PER:
            crops[n].append((files[a["image_id"]], a["bbox"]))   # (파일명, COCO xywh)

# ── 알약별로 한 줄씩 조각 표시 + 평균 색(RGB) ──
fig, axes = plt.subplots(len(COMPARE), N_PER, figsize=(N_PER * 2.5, len(COMPARE) * 2.8))
for row, n in enumerate(COMPARE):
    for col in range(N_PER):
        ax = axes[row, col]
        ax.axis("off")
        if col >= len(crops[n]):
            continue
        fname, (x, y, w, h) = crops[n][col]
        img = Image.open(RAW_IMG / fname).convert("RGB")         # 화면 표시용 RGB
        crop = img.crop((x, y, x + w, y + h))                    # 정답 박스 부분만 자르기
        r, g, b = [int(v) for v in np.array(crop).reshape(-1, 3).mean(axis=0)]   # 조각의 평균 색
        ax.imshow(crop)
        ax.set_title(f"RGB({r},{g},{b})", fontsize=8)
        if col == 0:
            ax.text(-0.1, 0.5, n, transform=ax.transAxes, fontsize=10,
                    ha="right", va="center")                     # 줄 맨 앞에 알약 이름
    print(f"{n}: 조각 {len(crops[n])}개")
plt.tight_layout(); plt.show()


# ### 그림 저장
#
# `data/compare_crops.png`

# In[20]:


OUT = ROOT / "data/compare_crops.png"                       # 저장 위치 (git 제외 폴더)
fig.savefig(OUT, dpi=100, bbox_inches="tight")              # 방금 그린 그림을 파일로 저장
print("저장:", OUT, "| 존재:", OUT.exists())


# ## 실험 2 · 해상도 640 → 960

# ### 2-0. 채점 함수
#
# 학습과 같은 imgsz로 예측해서 채점하는 도구.

# In[21]:


def score_exp(weights, conf=0.001, max_det=300, iou=0.7, imgsz=640):
    """weights 모델로 검증 44장을 예측해 팀 평가 코드로 채점한다.
    imgsz는 학습할 때와 같아야 함 (960으로 학습 → 960으로 예측)"""
    m = YOLO(weights)
    preds = []
    for img_id, info in validation.items():
        r = m.predict(str(RAW_IMG / info["file_name"]), imgsz=imgsz, conf=conf,
                      iou=iou, max_det=max_det, device="mps", verbose=False)[0]
        W, H = info["width"], info["height"]
        for (x1, y1, x2, y2), k, s in zip(r.boxes.xyxy.tolist(), r.boxes.cls.tolist(), r.boxes.conf.tolist()):
            x1, x2, y1, y2 = max(0, x1), min(W, x2), max(0, y1), min(H, y2)
            if x2 <= x1 or y2 <= y1:
                continue
            preds.append((img_id, idx_to_cid[int(k)], s,
                          checked_box([x1, y1, x2 - x1, y2 - y1], info)))
    ap = evaluate(truth, preds)
    return mean(ap.values()), ap[0.95], preds

def score_all(weights, imgsz=640):
    """세 가지 점수 + 제출 필터 조건의 예측(클래스별 점수용)을 한 번에"""
    local, at95, _ = score_exp(weights, max_det=300, imgsz=imgsz)
    sub, _, sub_preds = score_exp(weights, max_det=4, imgsz=imgsz)
    return {"로컬 mAP": local, "mAP@0.95": at95, "제출 필터 mAP": sub}, sub_preds


# ### 2-1. 학습 (11n · 960)
#
# 결과 폴더: `data/runs/june_resample_960`

# In[22]:


HR_NAME = "june_resample_960"                   # 실험 이름
HR_SIZE = 960                                   # 입력 크기 (640 → 960: 각인이 약 1.5배 크게 보임)
assert not (RUNS / HR_NAME).exists(), f"이미 같은 이름의 결과가 있음: {RUNS / HR_NAME}"

model_hr = YOLO("yolo11n.pt")

# 재샘플링 실험과 비교해 바뀐 것: imgsz 하나뿐
model_hr.train(
    data=str(EXP / "data.yaml"),   # 재샘플링 데이터 (291장)
    epochs=RS_EPOCHS,              # 31 (재샘플링과 같음)
    imgsz=HR_SIZE,                 # ← 960
    batch=8,                       # 큰 이미지라 메모리 절약 (기본 16). 메모리 오류 나면 4로
    seed=42,
    deterministic=True,
    fliplr=0.0,
    device="mps",
    project=str(RUNS),
    name=HR_NAME,
)
BEST_HR = RUNS / HR_NAME / "weights/best.pt"
print("best 가중치:", BEST_HR, "| 존재:", BEST_HR.exists())


# ### 2-2. 실험 1과 비교
#
# **결론:** 로컬 mAP +0.43%p, mAP@0.95 −0.96%p, **제출 필터 mAP +1.50%p** (크레스토 +30.7%p) → **채택**.

# In[23]:


# 비교 기준을 재샘플링 모델로 (재샘플링을 새 기준으로 채택했으므로)
RS_SCORES, rs_p = score_all(BEST_RS, imgsz=640)
hr_scores, hr_p = score_all(BEST_HR, imgsz=HR_SIZE)   # ← 학습과 같은 960으로 예측

print(f"{'':14s} {'재샘플링':>9s} {'+960':>9s} {'차이':>9s}")
for k in RS_SCORES:
    d = hr_scores[k] - RS_SCORES[k]
    print(f"{k:14s} {RS_SCORES[k]:9.5f} {hr_scores[k]:9.5f} {d * 100:+8.2f}%p")

print(f"\n{'클래스 (제출 필터 조건)':30s} {'재샘플링':>8s} {'+960':>7s} {'차이':>8s}")
for n in ["크레스토정 20mg", "트라젠타정(리나글립틴)", "아토젯정 10/40mg", "글리틴정(콜린알포세레이트)"]:
    cid = name_to_id[n]
    a, b = class_ap(rs_p, cid), class_ap(hr_p, cid)
    print(f"{n:30s} {a:8.3f} {b:7.3f} {(b - a) * 100:+7.1f}%p")


# ### 2-3. 제출 CSV
#
# `data/submissions/june_resample_960.csv` (3,368행, 사진당 최대 4개)

# In[24]:


import pandas as pd                             # 제출 CSV

TEST_IMG = ROOT / "data/raw/test_images"         # 테스트 842장 (원본 그대로: 해상도 외 전처리 없음)
SUB_DIR = ROOT / "data/submissions"              # 제출 파일 폴더 (git 제외)
SUB_DIR.mkdir(parents=True, exist_ok=True)

test_paths = sorted(TEST_IMG.glob("*.png"))
assert len(test_paths) == 842, f"테스트 이미지 수 확인: {len(test_paths)}"

sub_model = YOLO(BEST_HR)                        # 재샘플링 + 960 모델
rows, ann_id = [], 1
for p in test_paths:
    image_id = int(p.stem)                       # 파일명 숫자 = image_id
    # 학습과 같은 960으로 예측, 제출 필터 조건(사진당 최대 4개)
    r = sub_model.predict(str(p), imgsz=HR_SIZE, conf=0.001, iou=0.7, max_det=4,
                          device="mps", verbose=False)[0]
    H, W = r.orig_shape                          # 원본 크기
    for (x1, y1, x2, y2), k, s in zip(r.boxes.xyxy.tolist(), r.boxes.cls.tolist(), r.boxes.conf.tolist()):
        x1, x2, y1, y2 = max(0, x1), min(W, x2), max(0, y1), min(H, y2)
        if x2 <= x1 or y2 <= y1:
            continue
        rows.append({"annotation_id": ann_id, "image_id": image_id,
                     "category_id": idx_to_cid[int(k)],          # 클래스 순번 → 원래 알약 ID
                     "bbox_x": round(x1, 2), "bbox_y": round(y1, 2),
                     "bbox_w": round(x2 - x1, 2), "bbox_h": round(y2 - y1, 2),
                     "score": round(s, 5)})
        ann_id += 1

sub = pd.DataFrame(rows)
SUB_PATH = SUB_DIR / "june_resample_960.csv"
sub.to_csv(SUB_PATH, index=False)

# ── 제출 전 확인 ──
print("저장:", SUB_PATH)
print("행 수:", len(sub), "| 예측된 이미지:", sub["image_id"].nunique(), "/", len(test_paths))
print("사진당 최대 박스:", sub.groupby("image_id").size().max())
print("클래스 ID가 모두 원래 ID인가:", sub["category_id"].isin(valid_cids).all())


# ## 실험 3 · 모델 11n → 11s

# ### 3-1. 학습 (11s · 960)
#
# 결과 폴더: `data/runs/june_resample_960_s`

# In[25]:


# ── 실험: YOLO11s + 재샘플링 + 960 (직전 실험과 비교해 모델 크기만 바뀜) ──
S_NAME = "june_resample_960_s"                  # 실험 이름 (결과 폴더 이름)
assert not (RUNS / S_NAME).exists(), f"이미 같은 이름의 결과가 있음: {RUNS / S_NAME}"

model_s = YOLO("yolo11s.pt")    # 11n → 11s (처음 실행 시 자동 다운로드)
model_s.train(
    data=str(EXP / "data.yaml"),   # 재샘플링 데이터 (291장, 보류 8장 제외 = 팀 세팅)
    epochs=RS_EPOCHS,              # 31 (직전 실험과 같음)
    imgsz=HR_SIZE,                 # 960
    batch=8,
    seed=42,
    deterministic=True,
    fliplr=0.0,
    device="mps",
    project=str(RUNS),             # 절대경로라 data/runs 아래에 저장됨
    name=S_NAME,
)
BEST_S = RUNS / S_NAME / "weights/best.pt"     # 학습된 모델 경로

# ── 채점: 직전 최고 모델(11n + 960)과 비교 ──
HR_SCORES, hr_p = score_all(BEST_HR, imgsz=HR_SIZE)   # 11n 점수
s_scores, s_p = score_all(BEST_S, imgsz=HR_SIZE)       # 11s 점수

# 전체 점수 비교 표
print(f"{'':14s} {'11n':>9s} {'11s':>9s} {'차이':>9s}")
for k in HR_SCORES:
    d = s_scores[k] - HR_SCORES[k]
    print(f"{k:14s} {HR_SCORES[k]:9.5f} {s_scores[k]:9.5f} {d * 100:+8.2f}%p")

# 헷갈리던 클래스 비교 표 (제출 필터 조건)
print(f"\n{'클래스 (제출 필터 조건)':30s} {'11n':>7s} {'11s':>7s} {'차이':>8s}")
for n in ["크레스토정 20mg", "트라젠타정(리나글립틴)", "아토젯정 10/40mg"]:
    cid = name_to_id[n]
    a, b = class_ap(hr_p, cid), class_ap(s_p, cid)
    print(f"{n:30s} {a:7.3f} {b:7.3f} {(b - a) * 100:+7.1f}%p")


# ## 최종 · 224장 전체로 학습

# ### 4-1. 224장(train 180 + val 44) 재샘플링 데이터
#
# **결과:** 224장 → 314장, 에포크 36.

# In[26]:


# ── 224장(train 180 + val 44) 전체로 재샘플링 데이터 만들기 ──
# 규칙은 기존 재샘플링과 동일: 희소 클래스가 든 사진을 최대 3배까지 복제
FULL = ROOT / "data/processed/exp_resample_full"      # 새 폴더 (기존 exp_resample은 그대로 둠)
assert not FULL.exists(), f"이미 폴더가 있음: {FULL}"

def link(src, dst):
    # 하드링크로 연결해서 용량을 쓰지 않음. 안 되면 복사
    try:
        os.link(src, dst)
    except OSError:
        import shutil; shutil.copy2(src, dst)

def find_image(split, stem):
    # 라벨 파일 이름(stem)과 같은 이미지 파일 찾기 (확장자 무관)
    hits = [p for p in (BASE / "images" / split).glob(stem + ".*")]
    assert len(hits) == 1, f"이미지를 못 찾거나 여러 개: {split}/{stem}"
    return hits[0]

# 1) train + val 라벨을 모두 모음 → (split, 라벨 경로) 목록
all_labels = [(s, p) for s in ["train", "val"] for p in sorted((BASE / "labels" / s).glob("*.txt"))]

# 2) 224장 전체 기준으로 클래스별 박스 개수 세기
def classes_in(label_path):
    return [int(line.split()[0]) for line in label_path.read_text().splitlines() if line.strip()]
full_count = Counter(c for _, p in all_labels for c in classes_in(p))

# 3) 사진마다 반복 횟수 계산 후 복제해서 학습 폴더에 넣기
for sub in ["images/train", "labels/train", "images/val", "labels/val"]:
    (FULL / sub).mkdir(parents=True)

n_full = 0
for split, lp in all_labels:
    cls = classes_in(lp)
    rep = min(MAX_REPEAT, max((math.ceil(TARGET / full_count[c]) for c in cls), default=1))
    img = find_image(split, lp.stem)
    for i in range(rep):
        suffix = "" if i == 0 else f"_rs{i}"          # 첫 장은 원래 이름, 복제본은 _rs1, _rs2
        link(img, FULL / "images/train" / f"{lp.stem}{suffix}{img.suffix}")
        link(lp,  FULL / "labels/train" / f"{lp.stem}{suffix}.txt")
        n_full += 1

# 4) val 폴더: YOLO가 val 경로를 요구해서 형식상 기존 44장을 넣음 (점수는 무시)
for lp in sorted((BASE / "labels/val").glob("*.txt")):
    img = find_image("val", lp.stem)
    link(img, FULL / "images/val" / img.name)
    link(lp,  FULL / "labels/val" / lp.name)

# 5) data.yaml: 기존 것을 복사하고 path 줄만 새 폴더로 바꿈
yaml_lines = (BASE / "data.yaml").read_text().splitlines()
yaml_lines = [f"path: {FULL}" if l.startswith("path:") else l for l in yaml_lines]
(FULL / "data.yaml").write_text("\n".join(yaml_lines) + "\n")

# 6) 에포크: 기존 규칙(원본 사진 1장당 약 50번 학습)을 그대로 적용
FULL_EPOCHS = round(50 * len(all_labels) / n_full)

print(f"원본 {len(all_labels)}장 → 재샘플링 후 {n_full}장, 에포크 {FULL_EPOCHS}")
print(f"최소 클래스 박스 수(재샘플링 전): {min(full_count.values())}, 클래스 수: {len(full_count)}")


# ### 4-2. 실험 3 에포크별 점수 확인
#
# **결론:** 22에포크 이후 mAP50-95 0.97~0.98로 수렴 → 에포크 수 충분.

# In[28]:


# ── 직전 11s 학습(june_resample_960_s)의 에포크별 검증 점수 확인 ──
import pandas as pd
log = pd.read_csv(RUNS / S_NAME / "results.csv")
log.columns = log.columns.str.strip()                     # 열 이름 앞뒤 공백 제거
cols = ["epoch", "metrics/mAP50-95(B)", "val/box_loss", "val/cls_loss"]
print(log[cols].tail(10).to_string(index=False))          # 마지막 10에포크
best = log.loc[log["metrics/mAP50-95(B)"].idxmax(), "epoch"]
print(f"\n최고 mAP50-95 에포크: {best} / 전체 {len(log)}")


# ### 4-3. 최종 학습 (11s · 960 · 224장 전체)
#
# 결과 폴더: `data/runs/june_final_full_s`

# In[31]:


# ── 최종 학습: 검증으로 고른 설정(11s + 재샘플링 + 960)을 224장 전체에 적용 ──
F_NAME = "june_final_full_s"
assert not (RUNS / F_NAME).exists(), f"이미 같은 이름의 결과가 있음: {RUNS / F_NAME}"

model_f = YOLO("yolo11s.pt")
model_f.train(
    data=str(FULL / "data.yaml"),
    epochs=FULL_EPOCHS,
    imgsz=HR_SIZE,          # 960
    batch=8,
    seed=42,
    deterministic=True,
    fliplr=0.0,
    val=False,              # 검증 생략 (val 44장이 학습에 들어가 있어 점수가 무의미함, 시간도 절약)
    device="mps",
    project=str(RUNS),
    name=F_NAME,
)
LAST_F = RUNS / F_NAME / "weights/last.pt"   # best.pt가 아니라 마지막 에포크 모델을 사용
print(LAST_F, LAST_F.exists())


# ### 4-4. 최종 제출 CSV
#
# `data/submissions/june_final_full_s.csv` (3,368박스)
#
# **결론: Kaggle 0.68211**

# In[32]:


# ── 최종 모델(last.pt)로 테스트 842장 예측 → 제출 CSV ──
import csv
TEST_IMG = ROOT / "data/raw/test_images"
SUB_PATH = ROOT / "data/submissions/june_final_full_s.csv"
assert LAST_F.exists(), f"모델이 없음: {LAST_F}"
assert not SUB_PATH.exists(), f"이미 같은 이름의 CSV가 있음: {SUB_PATH}"

m = YOLO(LAST_F)
rows, ann_id = [], 1
test_files = sorted(p for p in TEST_IMG.iterdir() if p.suffix.lower() in {".png", ".jpg", ".jpeg"})
for p in test_files:
    r = m.predict(str(p), imgsz=HR_SIZE, conf=0.001, iou=0.7, max_det=4,   # 검증한 제출 조건과 동일
                  device="mps", verbose=False)[0]
    H, W = r.orig_shape                                                    # 원본 이미지 크기
    for (x1, y1, x2, y2), k, s in zip(r.boxes.xyxy.tolist(), r.boxes.cls.tolist(), r.boxes.conf.tolist()):
        x1, y1, x2, y2 = max(0, x1), max(0, y1), min(W, x2), min(H, y2)    # 이미지 밖으로 나간 부분 자르기
        if x2 <= x1 or y2 <= y1:
            continue
        rows.append([ann_id, int(p.stem), idx_to_cid[int(k)],
                     round(x1, 2), round(y1, 2), round(x2 - x1, 2), round(y2 - y1, 2), round(s, 5)])
        ann_id += 1

SUB_PATH.parent.mkdir(parents=True, exist_ok=True)
with open(SUB_PATH, "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["annotation_id", "image_id", "category_id", "bbox_x", "bbox_y", "bbox_w", "bbox_h", "score"])
    w.writerows(rows)

# ── 제출 전 점검 ──
n_imgs = len({r[1] for r in rows})
print(f"테스트 이미지 {len(test_files)}장 중 예측 있는 이미지 {n_imgs}장, 박스 {len(rows)}개")
print(f"이미지당 박스 최대 {max(Counter(r[1] for r in rows).values())}개 (4 이하여야 함)")
print(SUB_PATH)
