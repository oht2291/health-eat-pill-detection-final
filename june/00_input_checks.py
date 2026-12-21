#!/usr/bin/env python
# coding: utf-8

# # 00 · 입력 점검: 박스 형식 + 정규화
#
# **원본:** `june_bbox_format_check.ipynb` (A), `june_normalization_check.ipynb` (B) — 코드·출력 그대로 복사
# **시트 항목:** 큰 작업 › 모델 입력 전처리 › 입력·라벨 변환 기준 점검
#
# ## 이 파일에 있는 것
# | 섹션 | 내용 | 결론 |
# |---|---|---|
# | A. 박스 형식 | COCO ↔ xyxy ↔ YOLO 변환, 클래스 ID 매핑, YOLO 라벨·예측 좌표 검증 | 변환·매핑 정상. 10에포크 검사용 11n으로 로컬 mAP@[0.75:0.95] **0.58787** (B와 같은 값 → 평가 과정 일치) |
# | B. 정규화 (YOLO) | 학습·예측의 색 순서(BGR/RGB)·0~1 변환 | **일치.** 파일 경로로 넘기고 직접 RGB 변환·/255 금지 (RGB 배열 −25.6%p, /255 → 0점) |
# | B. 정규화 (Faster R-CNN) | torchvision 전처리 | **RGB·0~1까지 직접**, Normalize는 금지 (모델이 함) |
#
# ## 최종 결론
# - 박스 좌표와 입력 전처리에는 **문제 없음** → 이후 실험(01~03)의 점수 차이는 전처리 탓이 아님.
# - YOLO는 "아무것도 하지 말 것", Faster R-CNN은 "RGB·0~1까지 직접" — **두 모델 규칙이 반대.**
#
# ⚠️ A의 원본은 **실행 결과가 저장되지 않은 채** 커밋되어 있어 출력이 없습니다. 결과를 보려면 위에서부터 다시 실행하세요.

# # A. 박스 형식 변환·좌표 검증

# ### A-0. 팀 COCO 라벨 불러오기
#
# 팀 기준 데이터(`data/processed/team_baseline`)의 학습·검증 라벨을 읽고 장수·박스 수·클래스 수를 출력.

# In[ ]:


import json
from pathlib import Path
from collections import Counter

ROOT = Path("..")                                  # june/ 기준 저장소 루트
RAW_IMG = ROOT / "data/raw/train_images"
TEAM = ROOT / "data/processed/team_baseline"

def load_coco(path):
    coco = json.loads(path.read_text(encoding="utf-8"))
    images = {img["id"]: img for img in coco["images"]}
    categories = {c["id"]: c["name"] for c in coco["categories"]}
    anns_by_image = {img_id: [] for img_id in images}
    for a in coco["annotations"]:
        anns_by_image[a["image_id"]].append(a)
    return images, categories, anns_by_image

train_images, categories, train_anns = load_coco(TEAM / "train_annotations.json")
val_images, _, val_anns = load_coco(TEAM / "validation_annotations.json")

print(f"학습 {len(train_images)}장 / 박스 {sum(map(len, train_anns.values()))}개")
print(f"검증 {len(val_images)}장 / 박스 {sum(map(len, val_anns.values()))}개")
print(f"클래스 {len(categories)}개")

# 이미지 1장 예시
img_id = next(iter(train_images))
img = train_images[img_id]
print(img["file_name"], img["width"], img["height"])
for a in train_anns[img_id]:
    print("  ", categories[a["category_id"]], a["bbox"])


# ### A-1. 정답 박스 그리기 함수
#
# COCO `[x, y, w, h]`(좌상단 기준 픽셀)를 이미지 위에 그림. 라벨의 이미지 크기와 실제 크기가 같은지도 확인.

# In[ ]:


import matplotlib.pyplot as plt
import matplotlib.patches as patches
from PIL import Image

# 알약 이름이 한글이라 macOS 한글 폰트 지정 (안 하면 글자가 네모로 깨짐)
plt.rcParams["font.family"] = "AppleGothic"
plt.rcParams["axes.unicode_minus"] = False

def draw_gt(img_id, images, anns_by_image, ax=None):
    """COCO 정답 박스([x, y, w, h], 좌상단 기준 픽셀)를 이미지 위에 그린다."""
    info = images[img_id]
    img = Image.open(RAW_IMG / info["file_name"])

    # 실제 이미지 크기와 라벨의 크기가 같은지 확인
    assert img.size == (info["width"], info["height"]), f"크기 불일치: {info['file_name']}"

    if ax is None:
        _, ax = plt.subplots(figsize=(8, 10))
    ax.imshow(img)

    for a in anns_by_image[img_id]:
        x, y, w, h = a["bbox"]
        ax.add_patch(patches.Rectangle((x, y), w, h,
                                       fill=False, edgecolor="lime", linewidth=2))
        ax.text(x, y - 5, f"{a['category_id']} {categories[a['category_id']]}",
                color="black", fontsize=8,
                bbox=dict(facecolor="lime", alpha=0.7, pad=1))

    ax.set_title(f"id={img_id} | 박스 {len(anns_by_image[img_id])}개", fontsize=9)
    ax.axis("off")
    return ax


# ### A-2. 무작위 사진에 정답 박스 그려보기
#
# 시드 42로 고정.

# In[ ]:


import random

random.seed(42)                                   # 매번 같은 사진이 나오도록 고정
sample_ids = random.sample(list(train_images), 6)

fig, axes = plt.subplots(2, 3, figsize=(18, 16))
for img_id, ax in zip(sample_ids, axes.flat):
    draw_gt(img_id, train_images, train_anns, ax)
plt.tight_layout()
plt.show()


# ### A-3. 좌표 변환 함수 + 클래스 ID 매핑
#
# COCO ↔ xyxy ↔ YOLO(정규화 중심좌표) 변환, 원래 알약 ID ↔ YOLO 순번(0~55) 매핑.

# In[ ]:


# ── 좌표 변환 ─────────────────────────────────────────
def coco_to_xyxy(b):
    x, y, w, h = b
    return [x, y, x + w, y + h]

def xyxy_to_coco(b):
    x1, y1, x2, y2 = b
    return [x1, y1, x2 - x1, y2 - y1]

def coco_to_yolo(b, img_w, img_h):
    x, y, w, h = b
    return [(x + w / 2) / img_w,      # 중심 x  → 너비로 나눔
            (y + h / 2) / img_h,      # 중심 y  → 높이로 나눔
            w / img_w,
            h / img_h]

def yolo_to_coco(b, img_w, img_h):
    cx, cy, w, h = b
    w_px, h_px = w * img_w, h * img_h
    return [cx * img_w - w_px / 2,    # 중심 → 좌상단
            cy * img_h - h_px / 2,
            w_px,
            h_px]

# ── 클래스 ID 매핑 (원래 알약 ID ↔ YOLO 순번 0..N-1) ─────
cat_ids = sorted(categories)                          # 정렬해서 순서 고정
id_to_yolo = {cid: i for i, cid in enumerate(cat_ids)}
yolo_to_id = {i: cid for cid, i in id_to_yolo.items()}
print(f"클래스 {len(cat_ids)}개 | 예: {cat_ids[0]} → 0, {cat_ids[-1]} → {len(cat_ids)-1}")


# ### A-4. 왕복 변환 오차 검사
#
# 모든 박스를 변환했다가 되돌려 최대 오차(px)를 잼. YOLO 값이 0~1 안인지, 클래스 ID 왕복도 확인.

# In[ ]:


def roundtrip_check(images, anns_by_image, yolo_decimals=6):
    """모든 박스를 변환했다가 되돌려 원래 값과의 최대 오차(픽셀)를 잰다."""
    max_err_xyxy = max_err_yolo = 0.0
    worst = None
    n = 0
    for img_id, anns in anns_by_image.items():
        W, H = images[img_id]["width"], images[img_id]["height"]
        for a in anns:
            b = a["bbox"]

            # COCO → xyxy → COCO
            back1 = xyxy_to_coco(coco_to_xyxy(b))
            err1 = max(abs(p - q) for p, q in zip(b, back1))

            # COCO → YOLO → (txt 파일처럼 소수 6자리 반올림) → COCO
            y = [round(v, yolo_decimals) for v in coco_to_yolo(b, W, H)]
            back2 = yolo_to_coco(y, W, H)
            err2 = max(abs(p - q) for p, q in zip(b, back2))

            # YOLO 값은 0~1 범위 안이어야 함
            assert all(0 <= v <= 1 for v in y), f"YOLO 범위 밖: {a['id']} {y}"

            # 클래스 ID 왕복
            assert yolo_to_id[id_to_yolo[a["category_id"]]] == a["category_id"]

            max_err_xyxy = max(max_err_xyxy, err1)
            if err2 > max_err_yolo:
                max_err_yolo, worst = err2, (a["id"], b, back2)
            n += 1
    return n, max_err_xyxy, max_err_yolo, worst

for name, imgs, anns in [("학습", train_images, train_anns),
                         ("검증", val_images, val_anns)]:
    n, e1, e2, worst = roundtrip_check(imgs, anns)
    print(f"[{name}] 박스 {n}개 | xyxy 최대오차 {e1:.6f}px | YOLO 최대오차 {e2:.6f}px")
    print(f"   YOLO 오차가 가장 큰 박스: id={worst[0]} 원본={worst[1]} 복원={[round(v, 3) for v in worst[2]]}")


# ### A-5. 왕복 결과 그림
#
# 초록 굵은 선 = 원본, 빨간 점선 = 복원. 완전히 겹쳐야 정상.

# In[ ]:


def draw_roundtrip(img_id, images, anns_by_image, ax):
    info = images[img_id]
    W, H = info["width"], info["height"]
    ax.imshow(Image.open(RAW_IMG / info["file_name"]))
    for a in anns_by_image[img_id]:
        b = a["bbox"]
        back = yolo_to_coco(coco_to_yolo(b, W, H), W, H)
        # 원본: 초록 굵은 선 / 복원: 빨간 점선 → 완전히 겹쳐야 정상
        ax.add_patch(patches.Rectangle(b[:2], b[2], b[3], fill=False, edgecolor="lime", linewidth=4))
        ax.add_patch(patches.Rectangle(back[:2], back[2], back[3], fill=False,
                                       edgecolor="red", linewidth=1.5, linestyle="--"))
    ax.set_title(f"id={img_id} | 초록=원본, 빨강=YOLO 왕복", fontsize=9)
    ax.axis("off")

fig, axes = plt.subplots(1, 3, figsize=(18, 8))
for img_id, ax in zip(sample_ids[:3], axes):
    draw_roundtrip(img_id, train_images, train_anns, ax)
plt.tight_layout()
plt.show()


# In[ ]:


# %pip install pyyaml


# ### A-6. YOLO 라벨 파일 생성
#
# `data/yolo_june`에 라벨 txt와 `data.yaml` 생성 (names 순서 = 클래스 ID 오름차순).

# In[ ]:


import yaml

OUT = ROOT / "data/yolo_june"

def write_yolo_labels(split, images, anns_by_image):
    label_dir = OUT / "labels" / split
    label_dir.mkdir(parents=True, exist_ok=True)
    for img_id, info in images.items():
        W, H = info["width"], info["height"]
        lines = []
        for a in anns_by_image[img_id]:
            cx, cy, w, h = coco_to_yolo(a["bbox"], W, H)
            lines.append(f"{id_to_yolo[a['category_id']]} {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}")
        (label_dir / (Path(info["file_name"]).stem + ".txt")).write_text("\n".join(lines) + "\n")
    return len(images)

n_tr = write_yolo_labels("train", train_images, train_anns)
n_va = write_yolo_labels("val", val_images, val_anns)

# data.yaml: names 순서 = id_to_yolo 순서 (클래스 ID 오름차순)
cfg = {"path": str(OUT.resolve()),
       "train": "images/train", "val": "images/val",
       "names": {i: categories[cid] for i, cid in enumerate(cat_ids)}}
(OUT / "data.yaml").write_text(yaml.safe_dump(cfg, allow_unicode=True, sort_keys=False),
                               encoding="utf-8")
print(f"라벨 생성: 학습 {n_tr}개, 검증 {n_va}개 → {OUT}")


# ### A-7. 받아 온 data.yaml의 클래스 매칭
#
# 팀원이 만든 YOLO 데이터의 클래스 이름 → 원래 알약 ID 매칭 확인.

# In[ ]:


import yaml   # 없으면 터미널에서: pip install pyyaml

# ▼ 받아 온 파일 위치에 맞게 수정
YOLO_DIR = ROOT / "data/processed/team_baseline_yolo"
YAML_PATH = YOLO_DIR / "data.yaml"
LABEL_DIRS = {"학습": YOLO_DIR / "labels/train",
              "검증": YOLO_DIR / "labels/val"}

cfg = yaml.safe_load(YAML_PATH.read_text(encoding="utf-8"))
names = cfg["names"]
if isinstance(names, dict):                 # {0: '이름', 1: ...} 형식
    names = [names[i] for i in sorted(names)]
print(f"data.yaml 클래스 {len(names)}개, 예: {names[:3]}")

# YOLO 순번 → 원래 알약 ID (이름이나 ID 문자열 둘 다 대응)
name_to_cid = {v: k for k, v in categories.items()}
yolo_idx_to_cid = {}
for i, n in enumerate(names):
    if n in name_to_cid:
        yolo_idx_to_cid[i] = name_to_cid[n]
    elif str(n).isdigit() and int(n) in categories:
        yolo_idx_to_cid[i] = int(n)
    else:
        print(f"⚠️ 매칭 안 되는 클래스: {i} → {n}")
print(f"매칭된 클래스 {len(yolo_idx_to_cid)}/{len(names)}개")


# ### A-8. YOLO 라벨 ↔ COCO 정답 대조
#
# 정답 박스마다 같은 클래스 중 IoU가 가장 높은 YOLO 박스를 찾아 비교. 정답 목록에 없는 txt(보류 8장)가 섞였는지 확인.

# In[ ]:


def iou(a, b):
    """COCO xywh 두 박스의 IoU"""
    ax1, ay1, ax2, ay2 = coco_to_xyxy(a)
    bx1, by1, bx2, by2 = coco_to_xyxy(b)
    iw = max(0, min(ax2, bx2) - max(ax1, bx1))
    ih = max(0, min(ay2, by2) - max(ay1, by1))
    inter = iw * ih
    return inter / (a[2] * a[3] + b[2] * b[3] - inter)

def check_yolo_labels(label_dir, images, anns_by_image):
    problems = []
    ious, max_px = [], 0.0
    n_files = 0
    for img_id, info in images.items():
        txt = label_dir / (Path(info["file_name"]).stem + ".txt")
        if not txt.exists():
            problems.append(f"라벨 파일 없음: {txt.name}")
            continue
        n_files += 1
        W, H = info["width"], info["height"]

        # YOLO 줄 → (원래 클래스 ID, COCO 박스)
        preds = []
        for line in txt.read_text().split("\n"):
            if not line.strip():
                continue
            k, cx, cy, w, h = line.split()
            cid = yolo_idx_to_cid.get(int(k))
            preds.append((cid, yolo_to_coco([float(cx), float(cy), float(w), float(h)], W, H)))

        gts = [(a["category_id"], a["bbox"]) for a in anns_by_image[img_id]]
        if len(preds) != len(gts):
            problems.append(f"박스 개수 다름: {info['file_name']} (YOLO {len(preds)} / 정답 {len(gts)})")

        # 정답 박스마다 같은 클래스 중 IoU가 가장 높은 YOLO 박스를 찾는다
        used = set()
        for gcid, gbox in gts:
            cands = [(iou(gbox, pbox), j) for j, (pcid, pbox) in enumerate(preds)
                     if pcid == gcid and j not in used]
            if not cands:
                problems.append(f"클래스 {gcid} 박스 없음 (또는 클래스 다름): {info['file_name']}")
                continue
            best_iou, j = max(cands)
            used.add(j)
            ious.append(best_iou)
            max_px = max(max_px, max(abs(p - q) for p, q in zip(gbox, preds[j][1])))
            if best_iou < 0.99:
                problems.append(f"위치 어긋남 IoU={best_iou:.3f}: {info['file_name']} 클래스 {gcid}")

    # 정답 목록에 없는 txt (보류 8장이 섞였는지 확인)
    expected = {Path(i["file_name"]).stem for i in images.values()}
    extra = sorted(p.stem for p in label_dir.glob("*.txt") if p.stem not in expected)
    return n_files, ious, max_px, problems, extra

for name, imgs, anns in [("학습", train_images, train_anns),
                         ("검증", val_images, val_anns)]:
    n_files, ious, max_px, problems, extra = check_yolo_labels(LABEL_DIRS[name], imgs, anns)
    print(f"\n[{name}] 라벨 파일 {n_files}/{len(imgs)}개 | 매칭 박스 {len(ious)}개 "
          f"| 최소 IoU {min(ious, default=0):.4f} | 최대 좌표오차 {max_px:.3f}px")
    print(f"   문제 {len(problems)}건 | 정답 목록에 없는 txt {len(extra)}개")
    for p in problems[:10]:
        print("   -", p)
    for e in extra[:5]:
        print("   + 목록 밖:", e)


# In[ ]:


# %pip install ultralytics


# ### A-9. 학습용 이미지 링크
#
# `data/yolo_june/images/train·val`에 이미지 링크.

# In[ ]:


import os

for split, imgs in [("train", train_images), ("val", val_images)]:
    d = OUT / "images" / split
    d.mkdir(parents=True, exist_ok=True)
    for info in imgs.values():
        dst = d / info["file_name"]
        if not dst.exists():
            os.symlink((RAW_IMG / info["file_name"]).resolve(), dst)   # 복사 대신 바로가기
print("이미지 링크:", len(list((OUT/"images/train").iterdir())), len(list((OUT/"images/val").iterdir())))


# ### A-10. 10에포크 검사용 학습 (11n)
#
# 점수용이 아니라 **좌표가 맞게 들어가는지** 보는 검사용 모델.

# In[ ]:


from ultralytics import YOLO

model = YOLO("yolo11n.pt")                      # 사전학습 가중치 자동 다운로드
model.train(data=str(OUT / "data.yaml"), imgsz=640, epochs=10, seed=42,
            fliplr=0.0, device="mps",           # M칩 맥 GPU. 오류 나면 "cpu"
            project=str(ROOT / "data/runs"), name="june_quick", exist_ok=True)


# ### A-11. 예측 좌표 → 팀 평가 코드로 채점
#
# CSV와 같은 COCO xywh로 바꾼 뒤 팀 검사 함수(`checked_box`)를 거쳐 채점.
#
# **결론:** 로컬 mAP@[0.75:0.95] **0.58787** (B-4와 같은 값 → 예측 좌표 변환·평가 과정 정상).

# In[ ]:


import sys
from statistics import mean
from ultralytics import YOLO

# 팀 평가 코드의 함수를 그대로 가져옴 (scripts/evaluate.py, 실행은 안 됨)
sys.path.insert(0, str((ROOT / "scripts").resolve()))
from evaluate import evaluate, load_validation, checked_box

validation, valid_cids, truth = load_validation((ROOT / "data/processed/team_baseline").resolve())

WEIGHTS = Path("runs/data/runs/june_quick/weights/best.pt")   # 팀원 가중치면 data/weights/best.pt
model = YOLO(WEIGHTS)
idx_to_cid = {i: name_to_cid[n] if n in name_to_cid else int(n) for i, n in model.names.items()}

predictions = []
for img_id, info in validation.items():
    r = model.predict(RAW_IMG / info["file_name"], imgsz=640, conf=0.001,
                      device="mps", verbose=False)[0]
    W, H = info["width"], info["height"]
    assert r.orig_shape == (H, W), f"크기 불일치: {info['file_name']}"
    for (x1, y1, x2, y2), k, s in zip(r.boxes.xyxy.tolist(), r.boxes.cls.tolist(), r.boxes.conf.tolist()):
        x1, x2, y1, y2 = max(0, x1), min(W, x2), max(0, y1), min(H, y2)
        if x2 <= x1 or y2 <= y1:
            continue
        cid = idx_to_cid[int(k)]
        assert cid in valid_cids, f"원래 클래스 ID가 아님: {cid}"
        # CSV에 쓰는 것과 똑같이 COCO xywh로 만든 뒤 팀 검사 함수를 거침
        box = checked_box(xyxy_to_coco([x1, y1, x2, y2]), info)
        predictions.append((img_id, cid, s, box))

scores = evaluate(truth, predictions)
print(f"검증 {len(validation)}장 | 정답 {len(truth)}개 | 예측 {len(predictions)}개")
print(" | ".join(f"mAP@{t:.2f} {ap:.5f}" for t, ap in scores.items()))
print(f"로컬 mAP@[0.75:0.95] {mean(scores.values()):.5f}")


# ---
#
# # B. 정규화 일치 여부 확인
#
# 아래는 원본 노트북 그대로입니다 (원래 설명 셀 포함).

# ## 결론 먼저 보기
#
# **작업**: 학습과 예측에서 픽셀 범위(0~255 / 0~1)와 색 순서(RGB / BGR)가 일치하는지, 라이브러리가 이미 하는 정규화를 두 번 하지 않는지 모델별로 확인했다.
#
# | 모델 | 전처리 순서 | 결론 |
# |---|---|---|
# | **YOLO** (ultralytics 8.4.229) | BGR로 읽음 → RGB 변환 → /255 → 모델 (**모두 라이브러리가 처리**) | 학습·예측 일치. **예측할 때 파일 경로로 넘기고, 직접 RGB 변환이나 /255를 하지 않는다.** (RGB 배열로 넘기면 −25.6%p, 직접 /255 하면 0점) |
# | **Faster R-CNN** (torchvision 0.29.2) | **사용자가** RGB·0~1로 준비 → 모델이 Normalize·리사이즈 | **RGB로 읽어 `to_tensor`로 넣고, Normalize는 직접 하지 않는다.** (`.float()`만 하거나 Normalize를 추가하면 오류 없이 결과가 달라짐) |
#
# **두 모델의 규칙은 반대다.** YOLO는 "아무것도 하지 말 것", Faster R-CNN은 "RGB·0~1까지는 직접 할 것".
#
# ---

# # 정규화 일치 여부 확인
#
# **작업**: 모델 입력 전처리 › 정규화 일치 여부 확인
# **목적**: 학습과 예측에서 이미지의 픽셀 범위(0~255 / 0~1)와 색 순서(RGB / BGR)가 같게 들어가는지 확인한다.
#
# **왜 확인하나**
# - 라이브러리가 이미 255로 나누는데 또 나누면 이미지가 거의 검게 들어간다.
# - OpenCV는 BGR, PIL은 RGB로 읽는다. 순서가 뒤집히면 색이 비슷한 알약끼리 혼동이 커진다.
# - Ultralytics는 numpy 배열을 **BGR로 간주**한다. RGB 배열을 넘기면 색이 뒤집혀 들어간다.
#
# **진행 순서**
# 1. 기본 설정: 데이터, 평가 함수, 모델 불러오기
# 2. 라이브러리 내부 코드로 전처리 방식 확인
# 3. 같은 사진을 여러 방식으로 넣어 결과 비교
# 4. 검증 44장 전체 점수로 영향 측정

# ## 1. 기본 설정
#
# 이후 셀에서 쓸 데이터, 평가 함수, 모델을 불러온다.
#
# - **검증 데이터**: 팀 공통 검증 44장과 정답 박스 147개 (`load_validation`)
# - **평가 함수**: 팀 평가 코드(`scripts/evaluate.py`)의 채점 함수를 그대로 사용해 팀 기준과 같은 방식으로 점수를 낸다.
# - **모델**: 박스 형식 검증 때 만든 10에포크 검사용 YOLO11n.
#   이번 작업은 **입력 방식끼리 결과를 비교**하는 것이라 점수 자체가 높을 필요는 없다.
# - **클래스 매핑**: 모델의 클래스 순번(0~55)을 원래 알약 ID(`category_id`)로 되돌리는 표
#
# **정상 결과**: `ultralytics 버전 | 검증 44 장`이 출력된다.

# In[1]:


# ── 라이브러리 불러오기 ──────────────────────────────────
import sys                      # 팀 스크립트 폴더를 import 경로에 추가할 때 사용
import json                     # 팀 라벨 JSON 읽기
from pathlib import Path        # 경로를 OS와 무관하게 다루기
from statistics import mean     # IoU 기준별 점수의 평균 계산

import numpy as np              # 이미지를 배열로 다루고 결과 비교
import cv2                      # OpenCV: 이미지를 BGR 순서로 읽음
from PIL import Image           # PIL: 이미지를 RGB 순서로 읽음
import ultralytics              # 버전 확인용
from ultralytics import YOLO    # YOLO 모델 불러오기·예측

# ── 경로 설정 (이 노트북은 june/ 폴더 안에 있으므로 한 단계 위가 저장소 루트) ──
ROOT = Path("..")                                                # 저장소 루트
RAW_IMG = ROOT / "data/raw/train_images"                         # 원본 이미지 폴더
TEAM = (ROOT / "data/processed/team_baseline").resolve()         # 팀 공통 라벨 폴더

# ── 팀 평가 코드의 함수 가져오기 (scripts/evaluate.py, 파일은 수정하지 않음) ──
sys.path.insert(0, str((ROOT / "scripts").resolve()))           # scripts 폴더를 import 경로에 추가
from evaluate import evaluate, load_validation, checked_box
# evaluate        : 정답과 예측으로 IoU 0.75~0.95 mAP 계산
# load_validation : 팀 검증 44장 정보와 정답 박스 불러오기
# checked_box     : COCO 박스가 이미지 범위 안인지 검사하고 xyxy로 변환

# ── 검증 데이터 불러오기 ──
validation, valid_cids, truth = load_validation(TEAM)
# validation : {이미지 ID: 이미지 정보(파일명, 너비, 높이)}
# valid_cids : 허용되는 원래 알약 ID 목록
# truth      : 정답 박스 목록 [(이미지 ID, 알약 ID, xyxy 박스), ...]

# ── 알약 이름 → 원래 알약 ID 표 ──
cats = json.loads((TEAM / "validation_annotations.json").read_text(encoding="utf-8"))["categories"]
name_to_cid = {c["name"]: c["id"] for c in cats}

# ── 모델 불러오기 (박스 형식 검증 때 학습한 10에포크 검사용 모델) ──
WEIGHTS = Path("runs/data/runs/june_quick/weights/best.pt")
model = YOLO(WEIGHTS)

# ── 모델 클래스 순번(0~55) → 원래 알약 ID 표 (모델에 저장된 이름 기준) ──
idx_to_cid = {i: name_to_cid[n] for i, n in model.names.items()}

# ── 확인 출력 ──
print("ultralytics", ultralytics.__version__, "| 검증", len(validation), "장")


# ## 2. 라이브러리 내부 전처리 확인
#
# Ultralytics가 학습과 예측에서 이미지를 **어떻게 읽고, 색 순서를 바꾸고, 정규화하는지**를 라이브러리 코드에서 직접 확인한다.
#
# | 단계 | 확인할 함수 | 찾을 내용 |
# |---|---|---|
# | 학습: 이미지 읽기 | `BaseDataset.load_image` | `cv2.imread` → BGR로 읽음 |
# | 학습: 모델 입력 형식 | `Format._format_img` | `[::-1]` → BGR을 RGB로 바꿈 |
# | 학습: 배치 정규화 | `DetectionTrainer.preprocess_batch` | `/ 255` → 0~1로 바꿈 |
# | 예측: 입력 전처리 | `BasePredictor.preprocess` | `[..., ::-1]` → BGR을 RGB로, `/= 255` → 0~1로 |
#
# **판단 기준**
# - 학습과 예측 모두 "BGR로 읽음 → RGB로 바꿈 → 255로 나눔" 순서면 **학습과 예측이 일치**한다.
# - 라이브러리가 이미 255로 나누므로 **사용자가 따로 정규화하면 안 된다.**
# - 예측 쪽은 입력이 **BGR이라고 가정**하고 RGB로 바꾼다. RGB 배열을 넘기면 색이 뒤집힌다.

# In[6]:


import inspect                                             # 함수의 소스 코드를 문자열로 가져오기
from ultralytics.data.base import BaseDataset              # 학습 데이터셋: 이미지 읽기
from ultralytics.data.augment import Format                # 학습 데이터 → 모델 입력 형식 변환
from ultralytics.models.yolo.detect import DetectionTrainer  # 학습: 배치 전처리
from ultralytics.engine.predictor import BasePredictor     # 예측: 입력 전처리

# 찾을 핵심 키워드: 이미지 읽기, 색 순서 바꾸기, 255로 나누기
KEYWORDS = ("imread", "::-1", "255", "bgr", "BGR", "half()", "float()")

def show_key_lines(label, func):
    """함수 소스에서 핵심 키워드가 들어간 줄만 줄 번호와 함께 출력한다."""
    print(f"===== {label} =====")
    try:
        lines = inspect.getsource(func).splitlines()       # 함수 소스를 줄 단위로 나눔
    except (TypeError, OSError) as e:                      # 버전에 따라 함수가 없을 수 있음
        print(f"  (소스를 가져올 수 없음: {e})\n")
        return
    hits = [(i, line) for i, line in enumerate(lines, 1)
            if any(k in line for k in KEYWORDS)]           # 키워드가 있는 줄만 고름
    for i, line in hits:
        print(f"  {i:3d}| {line.strip()}")
    if not hits:
        print("  (키워드가 들어간 줄 없음)")
    print()

# ── 학습 쪽 ──
show_key_lines("학습 ① 이미지 읽기 (BaseDataset.load_image)", BaseDataset.load_image)
show_key_lines("학습 ② 모델 입력 형식 (Format._format_img)", Format._format_img)
show_key_lines("학습 ③ 배치 정규화 (DetectionTrainer.preprocess_batch)", DetectionTrainer.preprocess_batch)

# ── 예측 쪽 ──
show_key_lines("예측 ① 입력 전처리 (BasePredictor.preprocess)", BasePredictor.preprocess)


# ### 2-1. 확인되지 않은 부분 전체 코드 보기
#
# 셀 2에서 키워드가 안 걸린 두 함수는 버전 8.4에서 실제 처리 코드가 다른 함수로 옮겨진 것으로 보인다.
# 함수 전체 코드를 출력해, 이미지를 읽고 색을 바꾸고 255로 나누는 부분이 **어느 함수를 호출하는지** 확인한다.
#
# - 학습 ① `BaseDataset.load_image`: 이미지를 읽는 함수를 찾는다.
# - 예측 ① `BasePredictor.preprocess`: BGR→RGB 변환과 255 나누기를 찾는다.

# In[7]:


# 함수 전체 소스를 줄 번호와 함께 출력한다 (키워드가 다른 함수에 있을 수 있어서)
def show_full(label, func):
    print(f"===== {label} =====")
    for i, line in enumerate(inspect.getsource(func).splitlines(), 1):
        print(f"  {i:3d}| {line}")
    print()

show_full("학습 ① BaseDataset.load_image", BaseDataset.load_image)
show_full("예측 ① BasePredictor.preprocess", BasePredictor.preprocess)


# ### 2-2. 실제로 읽고 정규화하는 함수 확인
#
# 2-1에서 실제 처리가 아래 함수로 옮겨진 것을 확인했다.
#
# - 학습: `load_image` → **`_load_source`** 에서 이미지를 읽는다.
# - 예측: `preprocess` → **`_normalize_batch`** 에서 색 변환과 255 나누기를 한다.
#
# **함께 확인된 점**: 예측에 torch 텐서를 넘기면 라이브러리는 "이미 RGB, 0~1"이라고 가정하고 아무 변환도 하지 않는다.
# 반대로 numpy·경로·PIL은 라이브러리가 변환해 준다. **입력 종류에 따라 사용자가 해야 할 일이 반대**다.

# In[8]:


# 실제 처리를 하는 하위 함수의 전체 코드를 출력한다 (show_full은 2-1에서 정의)
show_full("학습 ① 실제 이미지 읽기 (BaseDataset._load_source)", BaseDataset._load_source)
show_full("예측 ① 실제 정규화 (BasePredictor._normalize_batch)", BasePredictor._normalize_batch)


# ### 2-3. 라이브러리 코드 확인 결론 (ultralytics 8.4.229)
#
# | 단계 | 학습 | 예측 (numpy·경로·PIL 입력) |
# |---|---|---|
# | 읽기 | `_load_source`: `imread(...)  # BGR` | 입력을 BGR uint8로 가정 |
# | 색 순서 | `Format._format_img`: `img[::-1]` → RGB (`bgr=0.0` 기본값이면 항상) | `_normalize_batch`: `im.flip(1)  # BGR to RGB` |
# | 정규화 | `preprocess_batch`: `.float().div_(255)` | `_normalize_batch`: `.div_(255)` |
#
# - 학습과 예측 모두 **BGR로 읽음 → RGB로 변환 → 255로 나눔** 순서로 **일치**한다.
# - 사용자가 따로 정규화하거나 RGB로 바꾸면 **두 번 적용**된다.
# - 예외: torch 텐서를 넘기면 라이브러리가 아무 변환도 하지 않는다. 이때는 직접 RGB, 0~1로 맞춰야 한다.
# - 주의: 학습 설정 `bgr`을 0보다 크게 주면 일부 학습 이미지가 BGR 그대로 들어간다(색 증강). 기준 실험에서는 0으로 둔다.
#
# → 셀 3에서 실제 예측 결과로 이 결론을 확인한다.

# ## 3. 같은 사진을 여러 입력 방식으로 예측해 비교
#
# 셀 2에서 코드로 확인한 내용을 **실제 예측 결과**로 확인한다.
# 검증 사진 1장을 5가지 방식으로 모델에 넣고, 파일 경로로 넣은 결과(기준)와 같은지 비교한다.
#
# | 입력 방식 | 예상 | 이유 |
# |---|---|---|
# | 파일 경로 | 기준 | 라이브러리가 직접 읽음 |
# | numpy BGR (cv2로 읽음) | 같음 | 라이브러리가 가정하는 형식 그대로 |
# | PIL RGB | 같음 | 라이브러리가 PIL을 알아보고 맞게 변환 |
# | numpy RGB | **다름** | BGR로 가정하고 뒤집어서 색이 반대로 들어감 |
# | numpy를 255로 나눈 값 | **다름 또는 오류** | 라이브러리가 한 번 더 나눔 (두 번 정규화) |
#
# **비교 기준**: 박스 개수, 클래스, 좌표(1px 이내)가 모두 같으면 "같음"

# In[9]:


# ── 비교할 검증 사진 1장 고르기 ──
info = next(iter(validation.values()))                 # 검증 44장 중 첫 번째 사진 정보
path = RAW_IMG / info["file_name"]                     # 원본 이미지 경로

# ── 같은 사진을 5가지 방식으로 준비 ──
bgr = cv2.imread(str(path))                            # OpenCV로 읽기: BGR 순서, 0~255 정수
inputs = {
    "파일 경로 (기준)":       str(path),                              # 라이브러리가 직접 읽음
    "numpy BGR (cv2)":        bgr,                                    # 올바른 numpy 입력
    "PIL RGB":                Image.open(path).convert("RGB"),        # PIL 이미지 입력
    "numpy RGB (잘못된 예)":   bgr[..., ::-1].copy(),                  # 채널 순서를 RGB로 뒤집은 배열
    "numpy /255 (잘못된 예)":  bgr.astype(np.float32) / 255,           # 직접 0~1로 정규화한 배열
}

def predict(x):
    """입력 x를 예측해 박스·클래스·점수를 점수 높은 순으로 정렬해 돌려준다."""
    r = model.predict(x, imgsz=640, conf=0.25, device="mps", verbose=False)[0]
    order = r.boxes.conf.argsort(descending=True)      # 점수 높은 순서 (방식끼리 순서를 맞추기 위해)
    return (r.boxes.xyxy[order].cpu().numpy(),          # 박스 좌표 (원본 픽셀, xyxy)
            r.boxes.cls[order].cpu().numpy().astype(int),  # 클래스 순번
            r.boxes.conf[order].cpu().numpy())          # 신뢰도 점수

# ── 기준 결과 (파일 경로) ──
base_box, base_cls, _ = predict(inputs["파일 경로 (기준)"])
n_truth = sum(1 for t in truth if t[0] == info["id"])  # 이 사진의 정답 박스 수
print(f"사진: {info['file_name']} | 정답 박스 {n_truth}개\n")

# ── 방식별 예측 후 기준과 비교 ──
for name, x in inputs.items():
    try:
        box, cls, conf = predict(x)
    except Exception as e:                              # 잘못된 입력은 오류가 날 수 있음
        print(f"{name:22s} → 오류: {type(e).__name__}: {e}")
        continue
    same = (len(box) == len(base_box)                   # 박스 개수가 같고
            and (cls == base_cls).all()                 # 클래스가 모두 같고
            and np.allclose(box, base_box, atol=1.0))   # 좌표 차이가 1px 이내면 "같음"
    top = conf.max() if len(conf) else 0                # 가장 높은 신뢰도
    print(f"{name:22s} → 박스 {len(box)}개 | 최고 점수 {top:.3f} "
          f"| 기준과 {'같음 ✅' if same else '다름 ❌'}")


# ### 3-1. 사진 1장 비교 결과
#
# | 입력 방식 | 박스 수 | 최고 점수 | 기준과 비교 |
# |---|---|---|---|
# | 파일 경로 (기준) | 4 | 0.953 | - |
# | numpy BGR (cv2) | 4 | 0.953 | 같음 ✅ |
# | PIL RGB | 4 | 0.953 | 같음 ✅ |
# | numpy RGB (잘못된 예) | 3 | 0.562 | 다름 ❌ |
# | numpy /255 (잘못된 예) | 0 | 0.000 | 다름 ❌ |
#
# - 경로, cv2 BGR, PIL은 결과가 **완전히 같다** → 셀 2의 코드 확인 결론과 일치.
# - RGB 배열을 넘기면 색이 뒤집혀 들어가 최고 점수가 0.953 → 0.562로 떨어진다.
# - 직접 255로 나누면 두 번 정규화되어 **아무것도 검출하지 못한다.**
#
# → 사진 1장은 우연일 수 있으므로 셀 4에서 검증 44장 전체 점수로 영향을 측정한다.

# ## 4. 검증 44장 전체 점수로 영향 측정
#
# 셀 3의 차이가 실제 점수에 얼마나 영향을 주는지 **팀 평가 코드**로 측정한다.
# 입력 방식마다 검증 44장을 모두 예측하고 로컬 mAP@[0.75:0.95]를 계산한다.
#
# - 모델: 10에포크 검사용 YOLO11n (점수 자체가 아니라 **방식 간 차이**를 본다)
# - 신뢰도 기준 `conf=0.001`: mAP 계산에서 흔히 쓰는 값 (낮은 점수 박스까지 모두 포함)
# - 박스 형식 검증 때와 같은 변환(`xyxy` → COCO `xywh`)과 팀 검사 함수(`checked_box`)를 사용
#
# **예상**: 경로, cv2 BGR, PIL은 점수가 같고, 잘못된 두 방식은 낮게 나온다.
# 44장 × 5가지를 예측하므로 몇 분 걸린다.

# In[11]:


def score_with(load):
    """load(경로)로 만든 입력으로 검증 44장을 예측하고, 팀 평가 코드로 로컬 mAP를 계산한다."""
    preds = []                                              # 팀 평가 형식의 예측 목록
    for img_id, info in validation.items():
        x = load(RAW_IMG / info["file_name"])               # 입력 방식에 맞게 이미지 준비
        r = model.predict(x, imgsz=640, conf=0.001, device="mps", verbose=False)[0]
        W, H = info["width"], info["height"]                # 원본 이미지 크기
        for (x1, y1, x2, y2), k, s in zip(r.boxes.xyxy.tolist(),   # 박스 (원본 픽셀, xyxy)
                                          r.boxes.cls.tolist(),    # 클래스 순번
                                          r.boxes.conf.tolist()):  # 신뢰도
            x1, x2, y1, y2 = max(0, x1), min(W, x2), max(0, y1), min(H, y2)   # 이미지 밖으로 나간 부분 자르기
            if x2 <= x1 or y2 <= y1:                        # 잘라서 크기가 없어진 박스는 버림
                continue
            preds.append((img_id,                           # 이미지 ID
                          idx_to_cid[int(k)],               # 클래스 순번 → 원래 알약 ID
                          s,                                # 신뢰도
                          checked_box([x1, y1, x2 - x1, y2 - y1], info)))  # COCO xywh로 바꿔 팀 검사 후 xyxy로
    scores = evaluate(truth, preds)                         # IoU 0.75~0.95 기준별 mAP
    return mean(scores.values()), len(preds)                # 평균 mAP와 예측 박스 수

# ── 비교할 입력 방식 (경로를 받아 모델 입력을 만드는 함수) ──
loaders = {
    "파일 경로 (기준)":       lambda p: str(p),                                         # 경로 그대로
    "numpy BGR (cv2)":        lambda p: cv2.imread(str(p)),                             # cv2로 읽은 BGR
    "PIL RGB":                lambda p: Image.open(p).convert("RGB"),                   # PIL 이미지
    "numpy RGB (잘못된 예)":   lambda p: cv2.imread(str(p))[..., ::-1].copy(),           # RGB로 뒤집은 배열
    "numpy /255 (잘못된 예)":  lambda p: cv2.imread(str(p)).astype(np.float32) / 255,   # 직접 정규화한 배열
}

# ── 방식별 점수 계산·출력 ──
results = {}
for name, load in loaders.items():
    results[name], n_pred = score_with(load)
    print(f"{name:22s} → 로컬 mAP@[0.75:0.95] {results[name]:.5f} | 예측 {n_pred}개")

# ── 기준 대비 차이 ──
base = results["파일 경로 (기준)"]
print("\n기준 대비 차이")
for name, s in results.items():
    print(f"  {name:22s} {s - base:+.5f} ({(s - base) * 100:+.2f}%p)")


# ### 4-1. 검증 44장 점수 비교 결과
#
# | 입력 방식 | 로컬 mAP@[0.75:0.95] | 기준 대비 |
# |---|---|---|
# | 파일 경로 (기준) | 0.58787 | - |
# | numpy BGR (cv2) | 0.58787 | 0 |
# | PIL RGB | 0.58787 | 0 |
# | numpy RGB (잘못된 예) | 0.33219 | −25.57%p |
# | numpy /255 (잘못된 예) | 0.00000 | −58.79%p |
#
# - 기준 점수 0.58787은 박스 형식 검증 노트북의 결과와 같다 → 평가 과정 일치 확인.
# - 10에포크 검사용 모델 기준 수치이며, 감소 방향을 보기 위한 것이다.
#
# ## 5. 결론 (YOLO / ultralytics 8.4.229)
#
# 1. **학습과 예측의 전처리는 일치한다.** 둘 다 BGR로 읽음 → RGB로 변환 → 255로 나눔.
# 2. **사용자가 직접 정규화하면 안 된다.** 두 번 나누면 점수가 0이 된다.
# 3. **numpy 배열은 cv2로 읽은 BGR 그대로 넘긴다.** RGB로 바꿔 넘기면 오류 없이 점수만 크게 떨어진다(−25.6%p).
# 4. 경로, PIL, cv2 BGR 중 무엇을 써도 결과는 같다. **가장 안전한 방법은 파일 경로를 넘기는 것.**
# 5. torch 텐서로 넘길 때만 예외: 라이브러리가 변환하지 않으므로 직접 RGB, 0~1로 맞춰야 한다.
# 6. 학습 설정 `bgr`은 0(기본값)으로 둔다.
#
# **확인하지 않은 것**: Faster R-CNN(torchvision)은 규칙이 다르므로 별도 확인이 필요하다.

# ---
#
# # 6. Faster R-CNN (torchvision)
#
# 팀원이 Faster R-CNN으로 작업 중이므로, 작업 정의("사용한 모델별")에 따라 torchvision 검출 모델도 확인한다.
# torchvision은 YOLO(ultralytics)와 **사용자가 해야 할 일이 반대**인 부분이 있다.
#
# | 처리 | YOLO (ultralytics) | Faster R-CNN (torchvision) |
# |---|---|---|
# | 이미지 읽기 | 라이브러리 | **사용자** |
# | 색 순서 (RGB) | 라이브러리가 BGR→RGB 변환 | **사용자**가 RGB로 맞춤 |
# | 0~1 변환 (/255) | 라이브러리 | **사용자** |
# | 평균·표준편차 정규화 | 안 함 | **모델 내부**에서 함 |
# | 크기 조정 | 라이브러리 (640) | **모델 내부**에서 함 |
#
# **진행 순서**
# - 6-1. 라이브러리 코드 확인 (지금)
# - 6-2. 사전학습 모델로 입력 방식 비교 (지금)
# - 6-3. 팀원 코드 확인 (코드 공유 후)
# - 6-4. 팀원 모델로 검증 44장 점수 비교 (가중치 공유 후)

# ## 6-1. torchvision 내부 전처리 확인
#
# Faster R-CNN은 입력 이미지를 모델 안의 `GeneralizedRCNNTransform`에서 처리한다.
# 이 클래스가 **무엇을 해 주고, 무엇을 해 주지 않는지** 코드로 확인한다.
#
# | 확인할 함수 | 찾을 내용 |
# |---|---|
# | `GeneralizedRCNNTransform.normalize` | `image_mean`, `image_std`로 평균·표준편차 정규화 → 모델이 해 줌 |
# | `GeneralizedRCNNTransform.forward` | 255로 나누는 줄이 **없음** → 0~1 변환은 사용자 몫 |
# | 기본 설정값 | `image_mean`, `image_std`, `min_size`, `max_size` |
#
# **판단 기준**
# - `normalize`에 평균·표준편차 계산이 있으면 → 사용자가 `Normalize`를 하면 **두 번 적용**된다.
# - `forward`에 255로 나누거나 색 순서를 바꾸는 줄이 없으면 → 이미지는 **RGB, 0~1로 사용자가 준비**해야 한다.

# In[12]:


import torchvision                                                  # 버전 확인용
from torchvision.models.detection.transform import GeneralizedRCNNTransform  # 모델 내부 전처리 클래스
from torchvision.models.detection import fasterrcnn_resnet50_fpn    # Faster R-CNN 생성 함수

print("torchvision", torchvision.__version__, "\n")

# ── ① 평균·표준편차 정규화: 모델 내부에서 하는지 확인 ──
show_full("① GeneralizedRCNNTransform.normalize", GeneralizedRCNNTransform.normalize)

# ── ② 전체 흐름: 255로 나누기나 색 순서 변환이 있는지 확인 (키워드 줄만) ──
show_key_lines("② GeneralizedRCNNTransform.forward (255·색 순서 관련 줄)",
               GeneralizedRCNNTransform.forward)   # 아무 줄도 안 걸리면 → 모델이 해 주지 않음

# ── ③ 기본 설정값: 가중치 없이 모델 구조만 만들어 확인 (다운로드 없음) ──
m = fasterrcnn_resnet50_fpn(weights=None, weights_backbone=None)    # 빈 모델 (구조만)
t = m.transform                                                     # 모델 안의 전처리 객체
print("③ 모델 내부 전처리 설정")
print("   image_mean :", t.image_mean)                              # 정규화 평균 (RGB 순서)
print("   image_std  :", t.image_std)                               # 정규화 표준편차 (RGB 순서)
print("   min_size   :", t.min_size, "| max_size:", t.max_size)     # 크기 조정 기준


# ## 6-2. 사전학습 모델로 입력 방식 비교
#
# 알약으로 학습한 Faster R-CNN은 아직 없으므로 COCO 사전학습 모델로 비교한다.
# 알약을 맞히는지가 아니라 **입력 방식에 따라 결과가 달라지는지**를 본다.
# 같은 검증 사진 1장(셀 3과 동일)을 6가지 방식으로 넣고, 올바른 방법과 결과가 같은지 비교한다.
#
# | 입력 방식 | 예상 | 이유 |
# |---|---|---|
# | cv2 → RGB 변환 → `to_tensor` | 기준 | RGB, 0~1 (올바른 방법) |
# | PIL RGB → `to_tensor` | 같음 | PIL은 RGB로 읽음 (올바른 방법) |
# | cv2 BGR → `to_tensor` | **다름** | RGB로 안 바꿈 |
# | RGB `.float()`만 (0~255) | **다름** | 255로 안 나눔. 오류 없이 들어감 |
# | RGB 0~1 + `Normalize` | **다름** | 모델이 한 번 더 정규화 |
# | RGB uint8 그대로 | **오류** | 모델이 정수형을 거부 |
#
# - 처음 실행 시 사전학습 가중치(약 160MB)를 내려받는다.
# - 맥 GPU(MPS)에서 일부 연산이 불안정할 수 있어 **CPU**로 실행한다. 사진 1장당 수 초 걸린다.

# In[13]:


import torch                                                             # 텐서 다루기
from torchvision.models.detection import FasterRCNN_ResNet50_FPN_Weights  # 사전학습 가중치 정보
from torchvision.transforms.functional import to_tensor, normalize as tv_normalize
# to_tensor    : HWC uint8(0~255) → CHW float(0~1). 색 순서는 바꾸지 않음
# tv_normalize : 평균·표준편차 정규화 (잘못된 예를 만들 때만 사용)

# ── COCO 사전학습 Faster R-CNN 불러오기 (처음 실행 시 약 160MB 다운로드) ──
weights = FasterRCNN_ResNet50_FPN_Weights.DEFAULT
frcnn = fasterrcnn_resnet50_fpn(weights=weights).eval()    # eval(): 예측 모드
coco_names = weights.meta["categories"]                    # COCO 클래스 이름 (참고용)

# ── 셀 3과 같은 사진을 여러 방식으로 준비 (bgr, path는 셀 3에서 만든 변수) ──
rgb_np = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)              # BGR → RGB 배열
correct = to_tensor(rgb_np)                                # RGB, 0~1, CHW (올바른 입력)
frcnn_inputs = {
    "cv2→RGB→to_tensor (기준)":   correct,
    "PIL RGB→to_tensor":          to_tensor(Image.open(path).convert("RGB")),     # PIL은 RGB로 읽음
    "cv2 BGR→to_tensor (잘못)":    to_tensor(bgr),                                 # 색 순서를 안 바꿈
    "RGB .float()만 (잘못)":       torch.from_numpy(rgb_np).permute(2, 0, 1).float(),  # 255로 안 나눔
    "RGB 0~1 + Normalize (잘못)":  tv_normalize(correct, t.image_mean, t.image_std),   # 직접 정규화
    "RGB uint8 그대로 (잘못)":     torch.from_numpy(rgb_np).permute(2, 0, 1),       # 정수형 그대로
}

@torch.no_grad()                                           # 예측만 하므로 기울기 계산 끔
def frcnn_predict(x, thr=0.05):
    """이미지 텐서 1장을 예측해 점수 thr 이상인 박스·클래스·점수를 점수 높은 순으로 돌려준다."""
    out = frcnn([x])[0]                                    # 모델은 이미지 리스트를 받음
    keep = out["scores"] >= thr                            # 낮은 점수 박스 제외
    return (out["boxes"][keep].numpy(),                    # 박스 (원본 픽셀, xyxy)
            out["labels"][keep].numpy(),                   # COCO 클래스 번호
            out["scores"][keep].numpy())                   # 점수 (이미 높은 순으로 정렬됨)

# ── 기준 결과 ──
base_box, base_lbl, base_sc = frcnn_predict(frcnn_inputs["cv2→RGB→to_tensor (기준)"])
print(f"사진: {info['file_name']}")
print("기준 상위 3개:", [(coco_names[l], round(float(s), 3)) for l, s in zip(base_lbl[:3], base_sc[:3])], "\n")

# ── 방식별 예측 후 기준과 비교 ──
for name, x in frcnn_inputs.items():
    try:
        box, lbl, sc = frcnn_predict(x)
    except Exception as e:                                 # uint8 입력은 오류가 나야 정상
        print(f"{name:26s} → 오류: {type(e).__name__}")
        continue
    same = (len(box) == len(base_box)                      # 박스 개수가 같고
            and (lbl == base_lbl).all()                    # 클래스가 같고
            and np.allclose(box, base_box, atol=1.0))      # 좌표 차이가 1px 이내면 "같음"
    top = sc.max() if len(sc) else 0
    print(f"{name:26s} → 박스 {len(box):3d}개 | 최고 점수 {top:.3f} | 기준과 {'같음 ✅' if same else '다름 ❌'}")


# ### 6-2 결과 (COCO 사전학습 Faster R-CNN, 사진 1장)
#
# | 입력 방식 | 박스 수 | 최고 점수 | 기준과 비교 |
# |---|---|---|---|
# | cv2→RGB→to_tensor (기준) | 8 | 0.978 | - |
# | PIL RGB→to_tensor | 8 | 0.978 | 같음 ✅ |
# | cv2 BGR→to_tensor | 5 | 0.993 | 다름 ❌ |
# | RGB `.float()`만 (0~255) | 1 | 1.000 | 다름 ❌ (오류 없음) |
# | RGB 0~1 + Normalize | 8 | 0.944 | 다름 ❌ (개수는 같음) |
# | RGB uint8 | - | - | TypeError |
#
# - 올바른 방법은 **cv2로 읽어 RGB로 바꾼 뒤 `to_tensor`**, 또는 **PIL로 읽어 `to_tensor`**.
# - 잘못된 입력의 최고 점수가 오히려 더 높다 → **점수가 높다고 입력이 맞는 것은 아니다.**
# - `.float()`만 한 경우와 Normalize를 추가한 경우는 **오류 없이** 결과만 달라져 눈치채기 어렵다.
# - COCO 모델이라 클래스 이름(remote, frisbee)은 의미 없음. 입력 방식에 따른 차이만 본다.
#
# ## Faster R-CNN 결론 (torchvision 0.29.2)
#
# 1. **RGB로 넣는다.** cv2로 읽었다면 `cv2.cvtColor(img, cv2.COLOR_BGR2RGB)` 필요.
# 2. **0~1 float로 넣는다.** `to_tensor` 사용 권장. `.float()`만 하면 오류 없이 틀린다.
# 3. **Normalize를 직접 하지 않는다.** 모델 안의 `GeneralizedRCNNTransform`이 한다.
# 4. 크기 조정도 모델이 한다(min_size 800). 직접 리사이즈하면 박스 좌표를 원본으로 되돌려야 한다.
# 5. **학습과 예측에서 같은 함수로 이미지를 준비한다.** 학습 데이터셋과 예측 코드의 전처리가 따로 있으면 둘 다 확인한다.
