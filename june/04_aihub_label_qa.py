#!/usr/bin/env python
# coding: utf-8

# # 04 · AI Hub 라벨 오류 후보 찾기 (대회 기준 모델)
#
# **왜:** 03 › 6(진단 H)에서 AI Hub 라벨이 알약 옆으로 밀리거나 절반만 감싼 경우를 발견. 이런 라벨로 배우면 박스가 흐트러짐.
#
# **방법:** AI Hub를 한 번도 본 적 없는 **대회 데이터 전용 모델**(`june_final_full_s`, Kaggle 0.68211)로 AI Hub 사진 5,968장을 예측 →
# 라벨 박스마다 **종류와 상관없이 가장 많이 겹치는 예측 박스**와 IoU 계산 → IoU가 낮은 라벨을 후보로 뽑음.
#
# **파일을 바꾸지 않음.** 목록(CSV)과 그림만 만듦. 지울지는 그림을 보고 결정.
#
# ## 이 파일에 있는 것
# | 섹션 | 내용 | 결론 |
# |---|---|---|
# | 1. 예측 + IoU 계산 | 5,968장 예측, 라벨별 IoU를 CSV로 저장 | 라벨 박스 14,787개, pill 환경 16.6분 |
# | 2. 요약 + 그림 | IoU 구간별 비율, 클래스별 후보 수, 가장 많이 어긋난 12개 그림 | IoU 중앙값 0.972. **IoU < 0.80: 171개(1.2%) / 163장.** 그림 12개 모두 AI Hub 라벨이 틀림 |
# | 3. 신바로정 확인 | 후보 171개 중 44개(26%)가 신바로정 → 라벨 문제인지 모델 문제인지 | (실행 후 작성) |
#
# ## 지금까지 결론
# - AI Hub 라벨 오류는 **있지만 적음** (IoU < 0.80 기준 1.2%). 가린 사진 1.1% / 깨끗한 사진 1.3%로 비슷 → 가리기 작업 탓 아님
# - IoU < 0.95인 12.4%는 대회 224장만 배운 모델의 정밀도 한계가 섞여 있어 오류로 보지 않음
# - 오류 사진을 빼면 점수가 조금 오를 수 있지만, 1.2%라서 0.75 ↔ 0.98 차이를 설명하기엔 부족
# - 다음: 오류 사진을 뺀 재학습 → `05` 파일
#
# ## 결과물
# - `data/runs/diag_aihub_label_qa/label_qa.csv` — 라벨 박스 1개당 1줄
# - `data/runs/diag_aihub_label_qa/worst12.png` — 빨강 = AI Hub 라벨, 초록 = 대회 기준 모델 예측
# - `data/runs/diag_aihub_label_qa/sinbaro12.png` — 신바로정 후보 12개

# ## 1. 예측 + IoU 계산 (약 10분)
#
# - 대상: `extra/` 316장 + `extra_masked/` 5,652장
# - 모델: `data/runs/june_final_full_s/weights/last.pt` (학습과 같은 imgsz 960)
# - `conf=0.10`: 낮은 점수 박스도 받아서, "모델이 아예 못 찾음"과 "박스가 어긋남"을 구분
# - 가린 사진의 가린 자리는 라벨이 없으니 비교 대상이 아님 (라벨 박스 기준으로만 비교)
#
# **정상 결과:** 진행 표시 후 `저장: .../label_qa.csv | 라벨 박스 N개`

# In[1]:


# ── 1. 대회 기준 모델로 AI Hub 5,968장 예측 → 라벨 박스별 최고 IoU를 CSV로 저장 ──
import json, csv, time
from pathlib import Path
from ultralytics import YOLO

ROOT = Path("..").resolve()                                   # june/ 기준 저장소 루트
AIH = ROOT / "data/external/aihub"
WEIGHTS = ROOT / "data/runs/june_final_full_s/weights/last.pt"   # 대회 데이터만 학습한 모델
OUT = ROOT / "data/runs/diag_aihub_label_qa"
OUT.mkdir(parents=True, exist_ok=True)
CONF, IMGSZ = 0.10, 960

def iou(a, b):
    """COCO [x, y, w, h] 두 박스의 IoU"""
    ax2, ay2, bx2, by2 = a[0] + a[2], a[1] + a[3], b[0] + b[2], b[1] + b[3]
    iw = max(0, min(ax2, bx2) - max(a[0], b[0]))
    ih = max(0, min(ay2, by2) - max(a[1], b[1]))
    inter = iw * ih
    union = a[2] * a[3] + b[2] * b[3] - inter
    return inter / union if union > 0 else 0.0

def bad_box(b, W, H, min_side=40, max_ratio=4.0, tol=5):
    """02 › 5와 같은 박스 이상 기준 (빈 박스, 너무 작음, 너무 길쭉함, 이미지 밖)"""
    if len(b) != 4:
        return True
    x, y, w, h = b
    if min(w, h) < min_side or max(w, h) / max(min(w, h), 1) > max_ratio:
        return True
    return x < -tol or y < -tol or x + w > W + tol or y + h > H + tol

# ① AI Hub 라벨 읽기: 두 폴더의 COCO json
items = []                                                   # (출처, 이미지 경로, 이미지 정보, [라벨 박스])
for src, folder, jname in [("extra", "extra", "extra_annotations.json"),
                           ("masked", "extra_masked", "extra_masked_annotations.json")]:
    coco = json.load(open(AIH / folder / jname))
    names = {c["id"]: c["name"] for c in coco["categories"]}
    by_img = {}
    for a in coco["annotations"]:
        by_img.setdefault(a["image_id"], []).append(a)
    for im in coco["images"]:
        items.append((src, AIH / folder / "train_images" / im["file_name"], im, by_img.get(im["id"], [])))
print(f"AI Hub 사진 {len(items)}장 / 라벨 박스 {sum(len(x[3]) for x in items)}개")

# ② 예측 + 비교
model = YOLO(str(WEIGHTS))
rows, t0 = [], time.time()
for k, (src, path, im, anns) in enumerate(items, 1):
    r = model.predict(str(path), imgsz=IMGSZ, conf=CONF, max_det=20, verbose=False)[0]
    preds = []                                               # (COCO 박스, 예측 클래스 이름, 점수)
    for (x1, y1, x2, y2), c, s in zip(r.boxes.xyxy.tolist(), r.boxes.cls.tolist(), r.boxes.conf.tolist()):
        preds.append(([x1, y1, x2 - x1, y2 - y1], model.names[int(c)], s))
    for a in anns:
        g = a["bbox"]
        best = max(preds, key=lambda p: iou(g, p[0]), default=None)    # 종류 무관, 가장 많이 겹치는 예측
        v = iou(g, best[0]) if best else 0.0
        rows.append({
            "source": src, "file": path.name, "category_id": a["category_id"], "name": names[a["category_id"]],
            "x": g[0], "y": g[1], "w": g[2], "h": g[3],
            "best_iou": round(v, 4),
            "pred_name": best[1] if best and v > 0 else "",
            "pred_conf": round(best[2], 3) if best and v > 0 else "",
            "same_class": (best[1] == names[a["category_id"]]) if best and v > 0 else "",
            "px": round(best[0][0], 1) if best else "", "py": round(best[0][1], 1) if best else "",
            "pw": round(best[0][2], 1) if best else "", "ph": round(best[0][3], 1) if best else "",
            "bad_box": bad_box(g, im["width"], im["height"]),
        })
    if k % 500 == 0:
        print(f"   {k}/{len(items)} ({(time.time() - t0) / 60:.1f}분)")

with open(OUT / "label_qa.csv", "w", newline="", encoding="utf-8-sig") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
    w.writeheader()
    w.writerows(rows)
print(f"저장: {OUT / 'label_qa.csv'} | 라벨 박스 {len(rows)}개 | {(time.time() - t0) / 60:.1f}분")


# ## 2. 요약 + 가장 많이 어긋난 12개 그림
#
# 1번 셀이 만든 CSV만 읽으므로 **1번을 다시 돌리지 않아도** 따로 실행 가능.
#
# **결과 보는 법**
# - IoU 0.8 미만 비율이 **몇 %** 수준이면 → 개별 라벨 오류. 그 사진만 빼면 됨
# - 특정 클래스에 몰려 있으면 → 대회 모델이 그 알약을 못 그리는 것일 수도 있음 (그림으로 확인)
# - 그림에서 **초록(모델)이 알약에 맞고 빨강(라벨)이 어긋나면** → AI Hub 라벨 오류 확정

# In[2]:


# ── 2. IoU 구간별 요약 + 클래스별 후보 수 + 가장 많이 어긋난 12개 그림 ──
import cv2, numpy as np, pandas as pd, matplotlib.pyplot as plt
from pathlib import Path

plt.rcParams["font.family"] = "AppleGothic"                 # 한글 알약 이름
ROOT = Path("..").resolve()
AIH = ROOT / "data/external/aihub"
OUT = ROOT / "data/runs/diag_aihub_label_qa"
df = pd.read_csv(OUT / "label_qa.csv")
df = df[~df["bad_box"]]                                      # 02에서 이미 학습 제외한 이상 박스는 빼고 봄

print(f"라벨 박스 {len(df)}개 / 사진 {df['file'].nunique()}장")
print(f"IoU 중앙값 {df['best_iou'].median():.3f} / 평균 {df['best_iou'].mean():.3f}")
for t in [0.95, 0.90, 0.80, 0.50]:
    m = df["best_iou"] < t
    print(f"   IoU < {t:.2f}: 박스 {m.sum():5d}개 ({m.mean():.1%}) / 사진 {df.loc[m, 'file'].nunique()}장")
print(f"   모델이 아예 못 찾음(IoU 0): {(df['best_iou'] == 0).sum()}개")

low = df[df["best_iou"] < 0.80]
print("\nIoU < 0.80 클래스 상위 10:")
print(low["name"].value_counts().head(10).to_string())
print("\n출처별 IoU < 0.80 비율:")
print(df.assign(low=df["best_iou"] < 0.80).groupby("source")["low"].mean().map("{:.1%}".format).to_string())

# 그림: IoU가 0보다 크고 가장 낮은 12개 (0은 모델이 못 찾은 경우라 따로 봄)
worst = df[df["best_iou"] > 0].nsmallest(12, "best_iou")
fig, axes = plt.subplots(4, 3, figsize=(12, 16))
for ax, (_, r) in zip(axes.ravel(), worst.iterrows()):
    folder = "extra" if r["source"] == "extra" else "extra_masked"
    img = cv2.cvtColor(cv2.imread(str(AIH / folder / "train_images" / r["file"])), cv2.COLOR_BGR2RGB)
    g = [int(r[c]) for c in ["x", "y", "w", "h"]]
    p = [int(r[c]) for c in ["px", "py", "pw", "ph"]]
    cv2.rectangle(img, (g[0], g[1]), (g[0] + g[2], g[1] + g[3]), (230, 0, 0), 4)   # 빨강 = AI Hub 라벨
    cv2.rectangle(img, (p[0], p[1]), (p[0] + p[2], p[1] + p[3]), (0, 200, 0), 4)   # 초록 = 대회 기준 모델
    x0, y0 = max(0, min(g[0], p[0]) - 80), max(0, min(g[1], p[1]) - 80)
    x1 = min(img.shape[1], max(g[0] + g[2], p[0] + p[2]) + 80)
    y1 = min(img.shape[0], max(g[1] + g[3], p[1] + p[3]) + 80)
    ax.imshow(img[y0:y1, x0:x1])
    ax.set_title(f"IoU {r['best_iou']:.2f} | {r['name'][:12]}\n{r['file'][:34]}", fontsize=8)
    ax.axis("off")
plt.tight_layout()
plt.savefig(OUT / "worst12.png", dpi=80)
plt.show()


# ## 3. 신바로정 확인
#
# IoU < 0.80 후보의 26%가 신바로정 (홀드아웃에서도 최저 0.849). 둘 중 무엇인지 확인:
# - **빨강(라벨)이 어긋나고 초록(모델)이 맞음** → AI Hub 신바로정 라벨이 틀림 → 그 사진을 뺌
# - **빨강이 맞고 초록이 어긋남** → 대회 모델이 신바로정을 못 그림 → 라벨은 정상, 빼면 안 됨
#
# 2번 셀처럼 CSV만 읽으므로 따로 실행 가능.

# In[3]:


# ── 3. 신바로정: 전체 분포 + IoU < 0.80 후보 12개 그림 ──
import cv2, pandas as pd, matplotlib.pyplot as plt
from pathlib import Path

plt.rcParams["font.family"] = "AppleGothic"
ROOT = Path("..").resolve()
AIH = ROOT / "data/external/aihub"
OUT = ROOT / "data/runs/diag_aihub_label_qa"
df = pd.read_csv(OUT / "label_qa.csv")
df = df[~df["bad_box"]]

sb = df[df["name"].str.contains("신바로")]
low = sb[sb["best_iou"] < 0.80]
print(f"신바로정 라벨 {len(sb)}개 / IoU 중앙값 {sb['best_iou'].median():.3f} / IoU < 0.80: {len(low)}개 ({len(low) / len(sb):.1%})")
print(f"전체 평균과 비교: IoU < 0.80 비율 {(df['best_iou'] < 0.80).mean():.1%}")
print(f"후보의 모델 예측 클래스: {low['pred_name'].fillna('(못 찾음)').value_counts().head(5).to_dict()}")
print(f"후보 사진 수: {low['file'].nunique()}장 / 각도별: {low['file'].str.extract(r'_(70|75|90)_')[0].value_counts().to_dict()}")
print(f"라벨 크기 중앙값(w×h): 후보 {low['w'].median():.0f}×{low['h'].median():.0f} / 정상 {sb[sb['best_iou'] >= 0.80]['w'].median():.0f}×{sb[sb['best_iou'] >= 0.80]['h'].median():.0f}")

show = low.sort_values("best_iou").head(12)
fig, axes = plt.subplots(4, 3, figsize=(12, 16))
for ax, (_, r) in zip(axes.ravel(), show.iterrows()):
    folder = "extra" if r["source"] == "extra" else "extra_masked"
    img = cv2.cvtColor(cv2.imread(str(AIH / folder / "train_images" / r["file"])), cv2.COLOR_BGR2RGB)
    g = [int(r[c]) for c in ["x", "y", "w", "h"]]
    cv2.rectangle(img, (g[0], g[1]), (g[0] + g[2], g[1] + g[3]), (230, 0, 0), 4)          # 빨강 = AI Hub 라벨
    x0, y0, x1, y1 = g[0], g[1], g[0] + g[2], g[1] + g[3]
    if pd.notna(r["px"]) and r["best_iou"] > 0:
        p = [int(r[c]) for c in ["px", "py", "pw", "ph"]]
        cv2.rectangle(img, (p[0], p[1]), (p[0] + p[2], p[1] + p[3]), (0, 200, 0), 4)      # 초록 = 대회 기준 모델
        x0, y0, x1, y1 = min(x0, p[0]), min(y0, p[1]), max(x1, p[0] + p[2]), max(y1, p[1] + p[3])
    x0, y0 = max(0, x0 - 80), max(0, y0 - 80)
    x1, y1 = min(img.shape[1], x1 + 80), min(img.shape[0], y1 + 80)
    ax.imshow(img[y0:y1, x0:x1])
    ax.set_title(f"IoU {r['best_iou']:.2f} | 예측 {str(r['pred_name'])[:10]}\n{r['file'][:34]}", fontsize=8)
    ax.axis("off")
plt.tight_layout()
plt.savefig(OUT / "sinbaro12.png", dpi=80)
plt.show()


# ## 4. 모델이 못 찾은 라벨 (IoU 0) 확인
#
# 3번에서 신바로정 IoU 0 후보 41개는 **라벨 정상, 모델이 못 찾은 것**으로 확인 → 빼면 안 됨.
# 신바로정 외 IoU 0 라벨도 같은지 확인:
# - 빨강이 **알약을 감쌈** → 모델 약점 → 남김
# - 빨강이 **빈 곳에 있음** → 라벨 오류 → 뺌

# In[4]:


# ── 4. 신바로정 외 IoU 0 라벨: 클래스 분포 + 24개 그림 (빨강 = AI Hub 라벨) ──
import cv2, pandas as pd, matplotlib.pyplot as plt
from pathlib import Path

plt.rcParams["font.family"] = "AppleGothic"
ROOT = Path("..").resolve()
AIH = ROOT / "data/external/aihub"
OUT = ROOT / "data/runs/diag_aihub_label_qa"
df = pd.read_csv(OUT / "label_qa.csv")
df = df[~df["bad_box"]]

zero = df[(df["best_iou"] == 0) & ~df["name"].str.contains("신바로")]       # 모델이 아무것도 안 겹친 라벨
print(f"신바로정 외 IoU 0 라벨: {len(zero)}개 / 사진 {zero['file'].nunique()}장")
print(zero["name"].value_counts().to_string())

show = zero.head(24)                                                      # 최대 24개
fig, axes = plt.subplots(6, 4, figsize=(14, 21))
for ax in axes.ravel():
    ax.axis("off")
for ax, (_, r) in zip(axes.ravel(), show.iterrows()):
    folder = "extra" if r["source"] == "extra" else "extra_masked"
    img = cv2.cvtColor(cv2.imread(str(AIH / folder / "train_images" / r["file"])), cv2.COLOR_BGR2RGB)
    x, y, w, h = int(r["x"]), int(r["y"]), int(r["w"]), int(r["h"])
    cv2.rectangle(img, (x, y), (x + w, y + h), (230, 0, 0), 4)          # 빨강 = AI Hub 라벨
    x0, y0 = max(0, x - 120), max(0, y - 120)                            # 주변이 보이게 여백 넉넉히
    x1, y1 = min(img.shape[1], x + w + 120), min(img.shape[0], y + h + 120)
    ax.imshow(img[y0:y1, x0:x1])
    ax.set_title(f"{r['name'][:12]}\n{r['file'][:34]}", fontsize=8)
plt.tight_layout()
plt.savefig(OUT / "zero_iou24.png", dpi=80)
plt.show()


# ## 5. 박스 어긋남 후보 전체 확인 (0 < IoU < 0.80)
#
# 2번에서는 가장 많이 어긋난 12개만 봤음. 나머지까지 전부 그림으로 보고 누가 틀렸는지 확인:
# - **초록(모델)이 알약에 맞고 빨강(라벨)이 어긋남** → 라벨 오류 (AI Hub가 처음부터 잘못 줌) → 뺌
# - **빨강(라벨)이 알약에 맞고 초록(모델)이 어긋남** → 모델 오류 → 라벨 정상, 남김
#
# 그림마다 번호(#)가 있어서, 모델 오류인 번호만 골라 적으면 됨.

# In[5]:


# ── 5. 0 < IoU < 0.80 후보 전체를 번호 붙여 그림으로 저장 (24개씩 여러 장) ──
import cv2, pandas as pd, matplotlib.pyplot as plt
from pathlib import Path

plt.rcParams["font.family"] = "AppleGothic"
ROOT = Path("..").resolve()
AIH = ROOT / "data/external/aihub"
OUT = ROOT / "data/runs/diag_aihub_label_qa"
df = pd.read_csv(OUT / "label_qa.csv")
df = df[~df["bad_box"]]

mis = df[(df["best_iou"] > 0) & (df["best_iou"] < 0.80)].sort_values("best_iou").reset_index(drop=True)
mis.index.name = "no"
mis[["file", "name", "best_iou", "pred_name"]].to_csv(OUT / "mis_all.csv", encoding="utf-8-sig")   # 번호 ↔ 파일 대조표
print(f"후보 박스 {len(mis)}개 / 사진 {mis['file'].nunique()}장 → 그림 {(len(mis) + 23) // 24}장")

for page in range(0, len(mis), 24):                                     # 24개씩 한 장
    part = mis.iloc[page:page + 24]
    fig, axes = plt.subplots(6, 4, figsize=(14, 21))
    for ax in axes.ravel():
        ax.axis("off")
    for ax, (no, r) in zip(axes.ravel(), part.iterrows()):
        folder = "extra" if r["source"] == "extra" else "extra_masked"
        img = cv2.cvtColor(cv2.imread(str(AIH / folder / "train_images" / r["file"])), cv2.COLOR_BGR2RGB)
        g = [int(r[c]) for c in ["x", "y", "w", "h"]]
        p = [int(r[c]) for c in ["px", "py", "pw", "ph"]]
        cv2.rectangle(img, (g[0], g[1]), (g[0] + g[2], g[1] + g[3]), (230, 0, 0), 4)    # 빨강 = AI Hub 라벨
        cv2.rectangle(img, (p[0], p[1]), (p[0] + p[2], p[1] + p[3]), (0, 200, 0), 4)    # 초록 = 대회 모델 예측
        x0, y0 = max(0, min(g[0], p[0]) - 80), max(0, min(g[1], p[1]) - 80)
        x1 = min(img.shape[1], max(g[0] + g[2], p[0] + p[2]) + 80)
        y1 = min(img.shape[0], max(g[1] + g[3], p[1] + p[3]) + 80)
        ax.imshow(img[y0:y1, x0:x1])
        ax.set_title(f"#{no} | IoU {r['best_iou']:.2f} | {r['name'][:10]}", fontsize=9)
    plt.tight_layout()
    path = OUT / f"mis_all_{page // 24 + 1}.png"
    plt.savefig(path, dpi=70)
    plt.close(fig)                                                      # 노트북에 띄우지 않고 파일로만 (화면이 너무 길어짐)
    print("저장:", path.name)


#  ### 5번 결과
# - 0 < IoU < 0.80 후보 82개(75장)를 **전부 그림으로 확인** (`mis_all_1~4.png`, 대조표 `mis_all.csv`)
# - **82개 모두 라벨 오류**: 초록(모델)은 알약에 맞고 빨강(AI Hub 라벨)이 어긋남. 모델 오류는 0개
#   - IoU 0.03~0.40: 박스가 빈 곳으로 크게 밀림 / 0.40~0.70: 알약 절반만 감쌈 / 0.70~0.80: 10~20px 밀림
# - #23은 위치뿐 아니라 **클래스도 틀림** (동아가바펜틴 알약에 "신바로정" 라벨)
# - 가린 사진·원본 사진의 오류 비율이 비슷 → 가리기 작업 탓이 아니라 **AI Hub 원본 라벨 문제**
# - → 뺄 목록 78장(어긋남 75 + 빈 곳 3) 확정

# ## 6. 뺄 목록 저장
# 5번 82개(75장) + 4번 빈 곳 라벨 3개 → 학습에서 뺄 AI Hub 사진 78장

# In[6]:


# ── 6. 학습에서 뺄 사진 목록 저장 (어긋남 75장 + 빈 곳 라벨 3장) ──
# 박스 어긋남: 0 < IoU < 0.80 (5번에서 82개 모두 라벨 오류로 확인)
mis = df[(df["best_iou"] > 0) & (df["best_iou"] < 0.80)][["source", "file"]].assign(reason="박스 어긋남")

# 빈 곳 라벨: 4번에서 확인한 3장 (알약이 없는 곳에 박스)
EMPTY = ["K-003614-016232-022347-027733", "K-003614-027733-028763-029667", "K-016262-020852-033880_0_2_0_2_70"]
emp = df[df["file"].apply(lambda f: any(f.startswith(k) for k in EMPTY)) & (df["best_iou"] == 0)
         & df["name"].str.contains("자누비아|트라젠타정|크레스토")][["source", "file"]].assign(reason="빈 곳 라벨")

# 합쳐서 사진 단위로 중복 제거 → 저장
excl = pd.concat([mis, emp]).drop_duplicates("file")
excl.to_csv(AIH / "label_qa_exclude.csv", index=False, encoding="utf-8-sig")
print(len(excl), "장 저장")
print(excl["reason"].value_counts())
