#!/usr/bin/env python
# coding: utf-8

# # 06 · 118종 학습 (AI Hub 원본 + 라벨 오류 78장 제외)
#
# **왜:** 05에서 test에 56종 외 알약이 있음을 확인했고, 팀원의 118종 모델(YOLO11s·640)이 Kaggle 0.99919를 기록함 (#31, 12번·15번 노트북).
# 팀원은 AI Hub 5개 묶음(TS_1·3·4·6·VS_1)을 썼고, 우리는 허용된 8개 묶음(1·3~8·VL_1)을 모두 씀. 04에서 찾은 라벨 오류 78장은 뺌.
#
# **질문:** 데이터를 늘리고 라벨 오류를 빼면 118종 모델이 더 나아지는가? 그리고 우리 쪽 재현 가능한 118종 모델을 만든다.
#
# **설정:** YOLO11s · 640 · 팀원과 같은 조건. 제출은 118종 예측을 모두 남기는 B 조건.
#
# ## 이 파일에 있는 것
# | 섹션 | 내용 | 결론 |
# |---|---|---|
# | 1. 후보 색인 | 허용 묶음의 라벨을 읽고 쓸 사진을 고름 (파일 저장 없음) | (실행 후 작성) |
# | 2. 데이터 만들기 | 사진·라벨 저장, 학습/검증 분할 | |
# | 3. 학습 | YOLO11s 640 | |
# | 4. 검증·제출 | B 조건으로 채점, Kaggle 비교 | |
#

# ## 1. 후보 색인 (파일 저장 없음)
#
# 02의 추출 규칙을 그대로 쓰되, **56종만 있는 사진만 고르는 조건을 뺌** → 118종 전부 사용.
#
# 제외: `-오류` 폴더 · 깨진 json · 사진 속 알약 중 라벨 없는 것 · 박스 좌표 이상 · 이미지 없음 · 대회 원본과 같은 사진 · **04의 라벨 오류 78장**

# In[4]:


# ── 1. 후보 색인: 허용 묶음 라벨을 읽고 118종 학습에 쓸 사진을 고름 (파일 저장 없음) ──
import re, json, zipfile
import pandas as pd
from pathlib import Path
from collections import Counter, defaultdict

ROOT = Path("..").resolve()
DL   = ROOT / "data/external/aihub/download"
AIH  = ROOT / "data/external/aihub"
BANNED = {"TL_2_조합.zip", "TS_2_조합.zip"}                         # 대회 규칙상 금지

cats = json.load(open(ROOT / "data/processed/team_baseline/train_annotations.json"))["categories"]
OURS = {c["id"] for c in cats}                                        # 대회 56종
raw_stems = {p.stem for p in (ROOT / "data/raw/train_images").glob("*")}   # 대회 원본과 중복 방지
EXCL = {Path(f).stem for f in pd.read_csv(AIH / "label_qa_exclude.csv")["file"]}   # 04 라벨 오류 78장
print("04 제외 목록:", len(EXCL), "장")

# 이미지 zip 8개를 파일 이름(stem)으로 색인
img_index = {}
for iz in sorted(DL.rglob("[TV]S_*_조합.zip")):
    assert iz.name not in BANNED, f"금지 파일: {iz.name}"
    for m in zipfile.ZipFile(iz).namelist():
        if m.endswith(".png") and not m.endswith("_index.png"):
            img_index[Path(m).stem] = (iz.name, m)
print("색인된 이미지:", len(img_index), "장")

picked, drop, seen = [], Counter(), set()
for lz in sorted(DL.rglob("[TV]L_*_조합.zip")):
    assert lz.name not in BANNED, f"금지 파일: {lz.name}"
    zl = zipfile.ZipFile(lz)
    by_stem = defaultdict(list)                                       # 사진 이름 → 알약별 json들
    for n in zl.namelist():
        if not n.endswith(".json"):
            continue
        parts = Path(n).parts
        if parts[-1].startswith("._") or "__MACOSX" in parts:
            drop["맥 메타파일"] += 1; continue
        if not re.fullmatch(r"K-\d{6}", parts[-2]):                   # "K-016551-오류" 같은 폴더
            drop["오류 표시 폴더"] += 1; continue
        by_stem[Path(n).stem].append(n)

    kept = 0
    for stem, jnames in sorted(by_stem.items()):
        codes = {int(c) for c in stem.split("_")[0].split("-")[1:]}  # 파일 이름의 약 조합
        try:
            docs = [json.loads(zl.read(n)) for n in jnames]
        except json.JSONDecodeError:
            drop["json 깨짐"] += 1; continue
        boxes = []                                                    # (클래스, x, y, w, h)
        for n, d in zip(jnames, docs):
            cid = int(Path(n).parts[-2][2:])                          # 폴더 이름의 K-코드 = 클래스
            boxes += [(cid, *a["bbox"]) for a in d["annotations"]]
        W, H = docs[0]["images"][0]["width"], docs[0]["images"][0]["height"]
        if {b[0] for b in boxes} != codes:
            drop["라벨 없는 알약 있음"] += 1; continue
        if {b[0] for b in boxes} != codes:
            drop["라벨 없는 알약 있음"] += 1; continue
        if any(len(b) != 5 or b[3] <= 0 or b[4] <= 0 or b[1] < 0 or b[2] < 0
               or b[1] + b[3] > W or b[2] + b[4] > H for b in boxes):   # 좌표 4개가 아니거나 사진 밖
            drop["박스 좌표 이상"] += 1; continue
        if stem not in img_index:
            drop["이미지 없음"] += 1; continue
        if stem not in img_index:
            drop["이미지 없음"] += 1; continue
        if stem in raw_stems or stem in seen:
            drop["대회 원본/중복"] += 1; continue
        if stem in EXCL:
            drop["04 라벨 오류"] += 1; continue
        seen.add(stem)
        picked.append({"stem": stem, "label_zip": lz.name, "image_zip": img_index[stem][0],
                       "W": W, "H": H, "boxes": boxes})
        kept += 1
    print(f"{lz.name:14s} → {kept}장")

print("\n제외 사유:", dict(drop))
n_box = Counter(b[0] for p in picked for b in p["boxes"])            # 클래스별 박스 수
n_img = Counter(c for p in picked for c in {b[0] for b in p["boxes"]})   # 클래스별 사진 수
print(f"\n고른 사진 {len(picked):,}장 · 박스 {sum(n_box.values()):,}개 · 클래스 {len(n_box)}종 "
      f"(대회 56종 중 {len(set(n_box) & OURS)}종 + 56종 외 {len(set(n_box) - OURS)}종)")
print("AI Hub에 없는 대회 클래스:", sorted(OURS - set(n_box)))
print(f"클래스별 사진 수: 최소 {min(n_img.values())} · 중앙값 {sorted(n_img.values())[len(n_img)//2]} · 최대 {max(n_img.values())}")
print("사진 적은 클래스 5개:", n_img.most_common()[-5:])


# ## 2. 데이터 만들기
# - 클래스 번호: 대회 56종은 기존 0~55 그대로, 56종 외 62종은 K-코드 순서로 56~117
# - 검증: 대회 검증 44장 + AI Hub 일부. AI Hub는 **약 조합 단위로** 나눠 같은 조합이 학습·검증에 동시에 들어가지 않게 함
#   - 대회 검증 44장과 같은 조합인 AI Hub 사진은 검증으로 보냄 (정보 새는 것 방지)
# - 저장 위치: `data/processed/aihub118_june/`

# In[5]:


# ── 2. YOLO 데이터 만들기: 사진·라벨 저장, 조합 단위 학습/검증 분할 ──
import random, shutil, csv

TEAM = ROOT / "data/processed/team_baseline_yolo"
OUT  = ROOT / "data/processed/aihub118_june"
assert not OUT.exists(), f"이미 있음 → 지우고 다시 실행: {OUT}"
SEED, VAL_FRAC = 42, 0.07

# 클래스 번호: 대회 56종(0~55 그대로) + 56종 외 62종(56~117, K-코드 순)
team_map = {int(k): int(v) for k, v in json.load(open(TEAM / "class_map.json")).items()}   # 번호 → 코드
new_codes = sorted(set(n_box) - set(team_map.values()))
code2idx = {c: i for i, c in team_map.items()}
code2idx.update({c: 56 + j for j, c in enumerate(new_codes)})
assert len(code2idx) == 118, len(code2idx)

# 조합 단위 분할: 대회 검증과 같은 조합 + 무작위 7% 조합 → 검증
combo = lambda stem: stem.split("_")[0]
team_val_combos = {combo(p.stem) for p in (TEAM / "images/val").iterdir()}
combos = sorted({combo(p["stem"]) for p in picked})
random.Random(SEED).shuffle(combos)
val_combos = set(combos[:int(len(combos) * VAL_FRAC)]) | (team_val_combos & set(combos))

for s in ("train", "val"):
    (OUT / "images" / s).mkdir(parents=True); (OUT / "labels" / s).mkdir(parents=True)

# 대회 데이터 224장: 기존 YOLO 라벨(0~55) 그대로 복사
for s in ("train", "val"):
    for img in (TEAM / "images" / s).iterdir():
        shutil.copy2(img, OUT / "images" / s / img.name)
        shutil.copy2(TEAM / "labels" / s / f"{img.stem}.txt", OUT / "labels" / s / f"{img.stem}.txt")

# AI Hub 사진: zip에서 꺼내 저장 + YOLO 라벨(정규화 cx cy w h) 작성
izips = {}
rows, cnt = [], Counter()
for i, p in enumerate(picked, 1):
    s = "val" if combo(p["stem"]) in val_combos else "train"
    iz = izips.setdefault(p["image_zip"], zipfile.ZipFile(next(DL.rglob(p["image_zip"]))))
    (OUT / "images" / s / f"{p['stem']}.png").write_bytes(iz.read(img_index[p["stem"]][1]))
    W, H = p["W"], p["H"]
    lines = [f"{code2idx[c]} {(x + w / 2) / W:.6f} {(y + h / 2) / H:.6f} {w / W:.6f} {h / H:.6f}"
             for c, x, y, w, h in p["boxes"]]
    (OUT / "labels" / s / f"{p['stem']}.txt").write_text("\n".join(lines) + "\n")
    rows.append({"stem": p["stem"], "split": s, "label_zip": p["label_zip"], "image_zip": p["image_zip"]})
    cnt[s] += 1
    if i % 2000 == 0:
        print(f"  {i:,}/{len(picked):,}장 저장", flush=True)

# data.yaml · 클래스 맵 · 목록 저장 (재현용)
team_names = {i: n for i, n in enumerate(
    [l.split(":", 1)[1].strip().strip('"') for l in open(TEAM / "data.yaml") if re.match(r"\s+\d+:", l)])}
names = {i: team_names[i] for i in range(56)}
names.update({code2idx[c]: f"K-{c:06d}" for c in new_codes})
with open(OUT / "data.yaml", "w") as f:
    f.write(f'path: "{OUT}"\ntrain: images/train\nval: images/val\nnames:\n')
    f.writelines(f'  {i}: "{names[i]}"\n' for i in range(118))
json.dump({i: c for c, i in sorted(code2idx.items(), key=lambda t: t[1])},
          open(OUT / "class_map.json", "w"), indent=1)
with open(OUT / "manifest.csv", "w", newline="", encoding="utf-8-sig") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)

n_tr, n_va = len(list((OUT / "images/train").iterdir())), len(list((OUT / "images/val").iterdir()))
print(f"\nAI Hub: 학습 {cnt['train']:,}장 · 검증 {cnt['val']:,}장 (검증 조합 {len(val_combos)}개, 대회 검증과 겹친 조합 {len(team_val_combos & set(combos))}개)")
print(f"전체:   학습 {n_tr:,}장 · 검증 {n_va:,}장 · 클래스 {len(code2idx)}종")
print("저장:", OUT)


# ## 3. 학습
# - YOLO11s · 640 · 35에포크 (팀원과 같은 해상도·에포크) · batch 16 · seed 42 · 좌우 반전 끔 (02와 같음)
# - 학습 중 검증은 끄고(시간 절약) 매 에포크 가중치를 저장 → 4번에서 팀 평가 코드로 에포크를 고름

# In[6]:


# ── 3-0. 1에포크 시험: 에러 없이 도는지 + 에포크당 시간 측정 ──
import time
from ultralytics import YOLO

DATA = ROOT / "data/processed/aihub118_june"
RUNS = ROOT / "data/runs"

t0 = time.time()
YOLO("yolo11s.pt").train(data=str(DATA / "data.yaml"), epochs=1, imgsz=640, batch=16,
                         seed=42, deterministic=True, fliplr=0.0, val=False,
                         project=str(RUNS), name="june_aihub118_test1ep", device="mps")
print(f"\n1에포크: {(time.time() - t0) / 60:.1f}분 → 35에포크 예상 {(time.time() - t0) * 35 / 3600:.1f}시간")


# In[7]:


# ── 3. YOLO11s 118종 본 학습 (640) ──
import time, random
import numpy as np
from ultralytics import YOLO

DATA = ROOT / "data/processed/aihub118_june"
RUNS = ROOT / "data/runs"
RUN  = "june_aihub118_s640"
EPOCHS = 35                      # 시각에 맞게: 35 / 30 / 25
assert not (RUNS / RUN).exists(), f"이미 있음 → 이름을 바꾸거나 지우기: {RUNS / RUN}"

random.seed(42); np.random.seed(42)
t0 = time.time()
print("시작:", time.strftime("%H:%M"), f"· {EPOCHS}에포크 · 예상 끝 {time.strftime('%H:%M', time.localtime(t0 + EPOCHS * 13 * 60))}", flush=True)
YOLO("yolo11s.pt").train(data=str(DATA / "data.yaml"), epochs=EPOCHS, imgsz=640, batch=16,
                         seed=42, deterministic=True, fliplr=0.0, val=False, save_period=1,
                         project=str(RUNS), name=RUN, device="mps")
print(f"끝: {time.strftime('%H:%M')} · {(time.time() - t0) / 3600:.1f}시간")


# ## 4. 에포크 선택 · 제출
# - 우리 검증 855장에서 30~35번째 에포크를 팀 평가 코드(mAP@0.75–0.95)로 채점 → 가장 높은 에포크 선택
# - 추론 설정은 02와 같음 (640 · conf 0.001 · iou 0.7 · 사진당 4개) + **118종 예측 모두 남김** (팀원 B 조건과 같은 취지)

# In[8]:


# ── 4. 30~35 에포크 검증 채점 → 최고 에포크로 제출 CSV ──
import importlib.util, csv
from statistics import mean
from PIL import Image
from ultralytics import YOLO

spec = importlib.util.spec_from_file_location("team_eval", ROOT / "scripts/evaluate.py")
metric = importlib.util.module_from_spec(spec); spec.loader.exec_module(metric)

DATA = ROOT / "data/processed/aihub118_june"
W_DIR = ROOT / "data/runs/june_aihub118_s640/weights"
idx2code = {int(k): int(v) for k, v in json.load(open(DATA / "class_map.json")).items()}
PRED = dict(imgsz=640, conf=0.001, iou=0.7, max_det=4, device="mps", stream=True, verbose=False)

# 검증 정답: YOLO 라벨(정규화) → 픽셀 xyxy
val_imgs = sorted((DATA / "images/val").iterdir())
truth = []
for i, p in enumerate(val_imgs):
    W, H = Image.open(p).size
    for line in open(DATA / "labels/val" / f"{p.stem}.txt").read().split("\n"):
        if line.strip():
            c, cx, cy, w, h = map(float, line.split())
            truth.append((i, idx2code[int(c)], ((cx - w/2) * W, (cy - h/2) * H, (cx + w/2) * W, (cy + h/2) * H)))
print(f"검증 {len(val_imgs)}장 · 정답 {len(truth)}박스")

def score(weight):
    preds = []
    for i, r in enumerate(YOLO(str(weight)).predict(source=[str(p) for p in val_imgs], **PRED)):
        for (x1, y1, x2, y2), c, s in zip(r.boxes.xyxy.tolist(), r.boxes.cls.tolist(), r.boxes.conf.tolist()):
            preds.append((i, idx2code[int(c)], s, (x1, y1, x2, y2)))
    m = metric.evaluate(truth, preds)
    return mean(m.values()), m[0.95]

results = {}
for ep in range(30, 36):
    w = W_DIR / f"epoch{ep}.pt"
    if not w.exists():
        w = W_DIR / "last.pt"                     # 35번째는 last.pt
    results[ep] = (w, *score(w))
    print(f"{ep}번째 에포크 | mAP@0.75–0.95 {results[ep][1]:.5f} · mAP@0.95 {results[ep][2]:.5f}", flush=True)

best = max(results, key=lambda e: results[e][1])
print(f"\n최고: {best}번째 에포크 · {results[best][1]:.5f}")

# 제출 CSV: 최고 에포크, 118종 예측 모두 남김
SUB = ROOT / "data/submissions" / f"june_aihub118_s640_e{best}.csv"
rows, n_img, n_extra = [], 0, 0
for r in YOLO(str(results[best][0])).predict(source=str(ROOT / "data/raw/test_images"), **PRED):
    n_img += 1; H, W = r.orig_shape
    for (x1, y1, x2, y2), c, s in zip(r.boxes.xyxy.tolist(), r.boxes.cls.tolist(), r.boxes.conf.tolist()):
        x1, y1, x2, y2 = max(0, x1), max(0, y1), min(W, x2), min(H, y2)
        code = idx2code[int(c)]; n_extra += code not in OURS
        rows.append([len(rows) + 1, int(Path(r.path).stem), code,
                     round(x1, 2), round(y1, 2), round(x2 - x1, 2), round(y2 - y1, 2), round(s, 5)])
SUB.parent.mkdir(parents=True, exist_ok=True)
with open(SUB, "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["annotation_id", "image_id", "category_id", "bbox_x", "bbox_y", "bbox_w", "bbox_h", "score"])
    w.writerows(rows)
print(f"제출 파일: 테스트 {n_img}장 · 박스 {len(rows)}개 (56종 외 {n_extra}개) → {SUB}")


# ## 결과 요약
#
# ### 1~2. 데이터
# - 허용 묶음(TL/TS 1·3~8, VL/VS 1) 12,009장 중 **11,696장 사용 (97.4%)**
#   - 제외: 박스 좌표 이상 188 · 04 라벨 오류 77 (78장 중 1장은 다른 조건에서 먼저 걸림) · 라벨 없는 알약 58 · 이미지 없음 5
# - AI Hub 116종 (대회 56종 중 54 + 56종 외 62) + 대회에만 있는 2종(3351, 3483) = **118종**
# - 분할: **학습 11,065장** (대회 180 + AI Hub 10,885) · **검증 855장** (대회 44 + AI Hub 811)
#   - AI Hub는 약 조합 단위로 나눔 (검증 조합 279개). 대회 검증과 겹치는 조합은 0개
#
# ### 3. 학습
# - YOLO11s · 640 · batch 16 · 35에포크 · seed 42 · 좌우 반전 끔 · M1 Max(MPS)
# - **7.6시간** (에포크당 약 13분)
# - 1에포크 시험에서 이미 검증 mAP50-95 0.967 → 데이터·라벨 변환 문제 없음
#
# ### 4. 에포크 선택 · 제출
# - 팀 평가 코드(mAP@0.75–0.95), 검증 855장 기준
#
# | 에포크 | mAP@0.75–0.95 | mAP@0.95 |
# |---:|---:|---:|
# | 31 | 0.97990 | 0.96002 |
# | 32 | 0.97965 | 0.96001 |
# | 33 | 0.97985 | 0.96074 |
# | 34 | 0.97973 | 0.96028 |
# | **35** | **0.97994** | 0.95985 |
#
# - ⚠️ 가중치 파일 이름은 0부터 셈 → `epoch30.pt` = 31번째, `epoch34.pt` = 35번째(= `last.pt`). 셀 출력의 "30~35번째"는 실제로 31~35번째
# - 31~35번째 차이 0.0003 이내 → 학습 수렴. **마지막 35번째** 선택
# - 제출 `june_aihub118_s640_e34.csv`(실제 35번째): 테스트 842장 · 박스 3,307개 (56종 외 462개)
# - NMS 시간 제한 경고: 모델을 불러온 직후 첫 사진에서만 1번 생김 → 결과 영향 없음 확인 (image_id 1 박스 4개 정상)
#
# ### Kaggle
# | 모델 | AI Hub | 학습 사진 | Public |
# |---|---|---:|---:|
# | 팀원 YOLO11s 33번째 | 5묶음 | (확인 필요) | **0.99919** |
# | **이번 06** | 8묶음 전체 · 오류 제외 | 11,065 | **0.99831** |
#
# ## 최종 결론
# - 같은 설정에서 AI Hub 데이터를 약 2.5~3배로 늘려도 **Public 점수는 오르지 않음** (−0.00088). 차이가 작아 "이득 없음"으로 봄
# - 가설 (확인 안 함): test와 가장 비슷한 대회 학습 사진의 비율이 약 5% → 1.6%로 묽어졌을 수 있음
# - 데이터 증가 효과와 라벨 오류 제외 효과는 이 실험으로 구분할 수 없음 (오류 77장은 학습의 0.7%라 영향은 작을 것으로 봄)
# - → 최종 후보는 팀원 모델(0.99919) 유지
# - 다음 후보: 대회 사진 비율을 높이는 실험 (대회 사진 반복 샘플링 또는 AI Hub 사진 수 상한)

# ## 5. 후처리 비교 (학습 없이, 같은 가중치)
# - 4번 제출은 클래스 상관없는 겹침 정리가 없어서, 한 알약에 다른 클래스 박스가 겹쳐 남은 사진이 70장 → 사진당 4개 제한에서 진짜 알약이 밀려났을 수 있음
# - 검증 855장을 한 번 예측(후보 최대 300개)하고, 후처리만 바꿔 팀 평가 코드로 채점
# - 가장 좋은 방식으로 테스트 제출 파일 생성 (제출 여부는 점수 보고 결정)

# In[9]:


# ── 5. 후처리 비교: 지금 방식 vs B(신뢰도 컷 + 클래스 무관 겹침 정리) ──
from collections import defaultdict
from statistics import mean

WEIGHT = W_DIR / "last.pt"                                 # 35번째(마지막) 에포크
RAW = dict(imgsz=640, conf=0.001, iou=0.7, max_det=300, device="mps", stream=True, verbose=False)

def raw_predict(paths):
    """사진별 후보 박스 [(클래스 코드, 점수, xyxy)]를 점수 높은 순으로"""
    out = []
    for r in YOLO(str(WEIGHT)).predict(source=[str(p) for p in paths], **RAW):
        H, W = r.orig_shape
        rows = [(idx2code[int(c)], s, (max(0, x1), max(0, y1), min(W, x2), min(H, y2)))
                for (x1, y1, x2, y2), c, s in zip(r.boxes.xyxy.tolist(), r.boxes.cls.tolist(), r.boxes.conf.tolist())]
        out.append(sorted(rows, key=lambda t: -t[1]))
    return out

def post(rows, minimum, dedupe, limit=4):
    """신뢰도 컷 → (선택) 클래스 무관 IoU 0.7 초과 겹침 제거 → 사진당 최대 4개. 남는 게 없으면 최고점 1개"""
    kept = []
    for row in rows:
        if row[1] < minimum:
            break
        if dedupe and any(metric.box_iou(row[2], k[2]) > 0.7 for k in kept):
            continue
        kept.append(row)
        if len(kept) == limit:
            break
    return kept or rows[:1]

VARIANTS = {                                               # 이름: (신뢰도 컷, 겹침 정리)
    "지금 방식 (4번 제출)":  (0.001, False),
    "겹침 정리만":           (0.001, True),
    "B · 컷 0.25":          (0.25, True),
    "B · 컷 0.40":          (0.40, True),
    "B · 컷 0.50":          (0.50, True),
}

val_raw = raw_predict(val_imgs)
print(f"검증 {len(val_raw)}장 예측 완료\n")
scores = {}
for name, (minimum, dedupe) in VARIANTS.items():
    preds = [(i, c, s, box) for i, rows in enumerate(val_raw) for c, s, box in post(rows, minimum, dedupe)]
    m = metric.evaluate(truth, preds)
    scores[name] = mean(m.values())
    print(f"{name:18s} | mAP@0.75–0.95 {scores[name]:.5f} · mAP@0.95 {m[0.95]:.5f} · 박스 {len(preds):,}개")

base = scores["지금 방식 (4번 제출)"]
best = max(scores, key=scores.get)
print(f"\n최고: {best} ({scores[best] - base:+.5f} vs 지금 방식)")

# 최고 방식으로 테스트 제출 파일 생성
test_imgs = sorted((ROOT / "data/raw/test_images").iterdir(), key=lambda p: int(p.stem))
test_raw = raw_predict(test_imgs)
minimum, dedupe = VARIANTS[best]
tag = best.split("(")[0].strip().replace(" · ", "_").replace(" ", "")
SUB5 = ROOT / "data/submissions" / f"june_aihub118_s640_e35_{tag}.csv"
rows_out, n_extra = [], 0
for p, rows in zip(test_imgs, test_raw):
    for c, s, (x1, y1, x2, y2) in post(rows, minimum, dedupe):
        n_extra += c not in OURS
        rows_out.append([len(rows_out) + 1, int(p.stem), c, round(x1, 2), round(y1, 2),
                         round(x2 - x1, 2), round(y2 - y1, 2), round(s, 5)])
with open(SUB5, "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["annotation_id", "image_id", "category_id", "bbox_x", "bbox_y", "bbox_w", "bbox_h", "score"])
    w.writerows(rows_out)
print(f"제출 파일: 테스트 {len(test_imgs)}장 · 박스 {len(rows_out):,}개 (56종 외 {n_extra}개) → {SUB5}")


# ## 6. 같은 시험지로 팀원 모델과 비교 (학습 없이 채점만)
# - 지금까지 두 점수(우리 0.97994, 팀원 0.985)는 서로 다른 검증셋으로 낸 것이라 직접 비교할 수 없음
# - 우리 검증 855장에서 팀원 학습에 쓰인 사진 234장, 같은 조합을 다른 각도로 찍은 사진 89장을 빼면 532장 → 두 모델 모두 조합 단위로 처음 보는 사진
#   - 대회 사진 44장(팀 공통 val) + AI Hub 488장
# - 두 모델: 우리 last.pt(35번째) vs 팀원 epoch32.pt(33번째, Kaggle 0.99919)
# - 같은 정답, 같은 팀 평가 코드, 같은 후처리(팀원 B 조건: 컷 0.25 + 겹침 정리 + 최대 4개), 같은 크기(640)
# - 클래스 번호 순서가 달라서(팀원은 K-코드 순, 우리는 대회 56종 먼저) 각자의 번호표로 K-코드로 바꾼 뒤 채점

# In[10]:


# ── 6. 두 모델 모두 처음 보는 532장으로 우리 vs 팀원 채점 ──
TEAM_PKG = Path.home() / "Downloads/pill118_team"
split = json.load(open(TEAM_PKG / "config/118/split.json"))
team_train = set(split["team_train"] + split["external_train"] + split["added_train"])
team_train_combos = {n.split("_")[0] for n in team_train}
comp_val = set(split["team_val"])                                     # 대회 사진 44장

# 시험지: 우리 검증 중 팀원이 사진도, 조합도 안 본 것
keep = [i for i, p in enumerate(val_imgs)
        if p.name not in team_train and p.name.split("_")[0] not in team_train_combos]
groups = {"전체": keep,
          "대회 사진": [i for i in keep if val_imgs[i].name in comp_val],
          "AI Hub 사진": [i for i in keep if val_imgs[i].name not in comp_val]}
print({k: len(v) for k, v in groups.items()})

# 팀원 번호표: yolo_index → K-코드 숫자
team_i2c = {int(r["yolo_index"]): int(r["source_numeric_code"])
            for r in csv.DictReader(open(TEAM_PKG / "config/118/class_map.csv", encoding="utf-8-sig"))}

MODELS = {"우리 last.pt": (W_DIR / "last.pt", idx2code),
          "팀원 epoch32.pt": (TEAM_PKG / "models/epoch32.pt", team_i2c)}
for name, (w, i2c) in MODELS.items():                                 # 번호표가 모델 안의 이름과 맞는지 확인
    names = YOLO(str(w)).names
    bad = [k for k, v in names.items() if v.startswith("K-") and int(v[2:]) != i2c[k]]
    assert not bad, f"{name} 번호표 불일치: {bad[:5]}"

paths = [val_imgs[i] for i in keep]
results = {}
for name, (w, i2c) in MODELS.items():
    preds = []
    for i, r in zip(keep, YOLO(str(w)).predict(source=[str(p) for p in paths], **RAW)):
        H, W = r.orig_shape
        rows = sorted([(i2c[int(c)], s, (max(0, x1), max(0, y1), min(W, x2), min(H, y2)))
                       for (x1, y1, x2, y2), c, s in zip(r.boxes.xyxy.tolist(), r.boxes.cls.tolist(), r.boxes.conf.tolist())],
                      key=lambda t: -t[1])
        preds += [(i, c, s, box) for c, s, box in post(rows, 0.25, True)]   # 팀원 B 조건
    results[name] = preds

print()
for g, ids in groups.items():
    ids = set(ids)
    t = [x for x in truth if x[0] in ids]
    line = []
    for name, preds in results.items():
        m = metric.evaluate(t, [p for p in preds if p[0] in ids])
        line.append(f"{name} {mean(m.values()):.5f} (0.95: {m[0.95]:.5f})")
    print(f"{g:8s} {len(ids):3d}장 · 정답 {len(t):,}개 | " + " | ".join(line))


# In[11]:


# ── 6-1. 우리 점수 다시 계산(5번 셀 예측 재사용) + 6번 오류 원인 확인 ──
ours5 = [(i, c, s, box) for i in keep for c, s, box in post(val_raw[i], 0.25, True)]
for g, ids in groups.items():
    ids = set(ids)
    t = [x for x in truth if x[0] in ids]
    m = metric.evaluate(t, [p for p in ours5 if p[0] in ids])
    print(f"{g:8s} {len(ids):3d}장 | 우리(5번 예측) {mean(m.values()):.5f} (0.95: {m[0.95]:.5f})")

i0 = keep[0]
print("\n사진:", val_imgs[i0].name)
print("정답      :", [(c, tuple(round(v) for v in b)) for j, c, b in truth if j == i0])
print("5번 예측  :", [(c, round(s, 3), tuple(round(v) for v in b)) for c, s, b in post(val_raw[i0], 0.25, True)])
print("6번 예측  :", [(c, round(s, 3), tuple(round(v) for v in b)) for j, c, s, b in results["우리 last.pt"] if j == i0])
print("6번 우리 예측 수:", len(results["우리 last.pt"]), "· 팀원:", len(results["팀원 epoch32.pt"]))


# ### 5. 후처리 비교 (같은 가중치, 검증 855장)
# | 방식 | mAP@0.75–0.95 | 박스 |
# |---|---:|---:|
# | 지금 방식 (4번 제출) | 0.97994 | 3,361 |
# | 겹침 정리만 | 0.97994 | 3,273 |
# | B · 컷 0.25 / 0.40 / 0.50 | 0.97994 | 3,268 |
#
# - 클래스 무관 겹침 정리로 박스 88개가 빠져도 점수 동일 → 빠진 박스는 모두 진짜 박스보다 신뢰도가 낮아 점수에 영향 없음
# - 사진당 4개 제한에 진짜 알약이 밀려난 경우도 없음 → **후처리는 Kaggle 점수 차이의 원인이 아님**
# - 최고 방식 제출 파일(`..._e35_지금방식.csv`)은 4번 제출과 같은 파일 → 제출 안 함
#
# ### 6. 같은 시험지로 팀원 모델과 비교 (학습 없이 채점만)
# - 두 검증 점수(우리 855장 0.97994, 팀원 968장 0.985)는 시험지가 달라 직접 비교 불가
# - 같은 AI Hub 묶음에서 골라 서로 겹침: 팀원 val 968장 중 837장이 우리 학습에 있고, 우리 val 855장 중 234장이 팀원 학습에 있음
# - 우리 val에서 팀원 학습 사진 234장 + 같은 조합의 다른 각도 사진이 팀원 학습에 있는 89장을 빼면 **532장** → 두 모델 모두 조합 단위로 처음 봄
# - 같은 정답, 팀 평가 코드, 팀원 B 후처리, 640. 클래스 번호는 각자 번호표로 K-코드로 바꿔 채점
#
# | 시험지 | 우리 last.pt | 팀원 epoch32.pt |
# |---|---:|---:|
# | 전체 532장 | **0.97503** | 0.96197 |
# | 대회 사진 44장 (정답 147개) | 0.98686 | **0.99173** |
# | AI Hub 사진 488장 | **0.97471** | 0.96098 |
#
# - ⚠️ 6번 셀은 우리 모델 예측을 첫 사진 1장만 모으고 멈춤(원인 미확인) → 우리 점수는 5번 셀 예측(같은 가중치, 같은 후처리)으로 다시 계산한 6-1 기준
# - 한계: 대회 사진 44장은 적어 0.005 차이는 박스 몇 개 수준 · AI Hub 정답은 우리 라벨(62종 미검수)이라 우리에게 약간 유리할 수 있음 · 팀원 예측 중 NMS 시간 초과 1회
#
# ### Kaggle
# | 모델 | AI Hub | 학습 사진 | Public |
# |---|---|---:|---:|
# | 팀원 YOLO11s 33번째 | 7묶음(TS 1·3~7, VS 1)에서 선별·검수 | 3,877 | **0.99919** |
# | **이번 06** | 8묶음 전체 · 오류 제외 | 11,065 | **0.99831** |
#
# ## 최종 결론
# - AI Hub 데이터를 약 3배로 늘려도 **Public 점수는 오르지 않음** (−0.00088)
# - 후처리는 원인이 아님 (5번)
# - 같은 시험지 비교(6번): **AI Hub 사진은 우리가 높고, 대회 사진은 팀원이 높음** → Kaggle 순서와 방향이 같음
#   - 묽어짐 가설(대회 사진 비율 약 5% → 1.6%)과 맞는 결과. 다만 대회 사진 44장이라 확정은 못 함
# - 데이터 증가 효과와 라벨 오류 제외 효과는 이 실험으로 구분할 수 없음
# - → 최종 후보는 팀원 모델(0.99919) 유지
# - 다음 후보: 대회 사진 비율을 높이는 실험 (대회 사진 반복 샘플링 또는 AI Hub 사진 수 상한)
