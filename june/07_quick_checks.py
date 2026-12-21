#!/usr/bin/env python
# coding: utf-8

# # 07 · 빠른 검증 → RT-DETR을 더한 앙상블 (06 모델 재사용)
#
# **왜:** 06 모델(Kaggle 0.99831)로 다시 학습하지 않고 점수를 올릴 방법을 찾고(1·2), 그 결론에 따라 구조가 다른 RT-DETR을 학습해 팀 최고 0.99948 조합(YOLO + Faster R-CNN H2)에 더한다(3~8).
#
# | 섹션 | 내용 | 결과 |
# |---|---|---|
# | 0. 준비 | 평가 코드, 검증 855장 정답, B 후처리 | |
# | 1. 예측 해상도 | 학습은 640, 예측만 640 · 800 · 960 | 640 0.97994(기준 일치) · 800 0.98003(차이 없음) · 960 0.97456(경계 정밀도 하락) → **640 유지** |
# | 2. 틀린 원인 나누기 | 정답 3,268박스를 정확·경계·혼동·못 찾음으로 분류 | 경계 1.65% · 못 찾음 0.58% · 혼동 0.09% → **손실은 경계, 재분류(ConvNeXt) 제외, RT-DETR 선택** |
# | 3. 앙상블 준비 | 세 모델 모두 처음 보는 검증 360장, 소라님 자료(PR #30), 0.99948 재현 | |
# | 4. RT-DETR 학습 | 4,000장 · 35에포크 · MPS (노트북에서 밤새) | |
# | 5. YOLO 재현 | Hoya-00님 epoch33·24 → B 후처리 → 좌표 평균, test로 확인 | |
# | 6. H2 예측 | 소라님 Faster R-CNN H2 원본 | |
# | 7. 기준 점수 → RT-DETR 확인 → 합치기 | YOLO·H2 단독, 2:1, RT-DETR 단독, 3개 WBF 비율별 | |
# | 8. test 후보 CSV | 오른 비율만 제출 검토 | |

# ## 0. 준비
# - 팀 평가 코드 `scripts/evaluate.py` (mAP@0.75–0.95, Kaggle과 같은 방식)
# - 검증 855장(대회 44 + AI Hub 811)의 정답: YOLO 라벨 → 원본 픽셀 xyxy, 클래스는 K-코드
# - 후처리: 팀원 B 조건 (클래스별 NMS conf 0.001 · IoU 0.7 · max_det 300 → 신뢰도 0.25 이상 · 클래스 무관 IoU 0.7 초과 중복 제거 · 사진당 최대 4개 · 없으면 최고점 1개)
# - 06에서 확인한 기준 점수: 640, B 후처리 → **0.97994**

# In[1]:


# ── 0. 준비: 평가 코드 · 검증 정답 · 후처리 (예측 없음) ──
import json, importlib.util, time, gc
from pathlib import Path
from statistics import mean
import torch
from PIL import Image
from ultralytics import YOLO

ROOT  = Path("..").resolve()
DATA  = ROOT / "data/processed/aihub118_june"                  # 06에서 만든 118종 데이터
W_DIR = ROOT / "data/runs/june_aihub118_s640/weights"           # 06 학습 결과 (last.pt = 35번째)

spec = importlib.util.spec_from_file_location("team_eval", ROOT / "scripts/evaluate.py")
metric = importlib.util.module_from_spec(spec); spec.loader.exec_module(metric)

idx2code = {int(k): int(v) for k, v in json.load(open(DATA / "class_map.json")).items()}   # 번호 → K-코드

# 검증 정답: YOLO 라벨(정규화) → 픽셀 xyxy
val_imgs = sorted((DATA / "images/val").iterdir())
truth = []
for i, p in enumerate(val_imgs):
    W, H = Image.open(p).size
    for line in open(DATA / "labels/val" / f"{p.stem}.txt").read().split("\n"):
        if line.strip():
            c, cx, cy, w, h = map(float, line.split())
            truth.append((i, idx2code[int(c)], ((cx - w/2) * W, (cy - h/2) * H, (cx + w/2) * W, (cy + h/2) * H)))

# 대회 사진 44장(팀 공통 val) / AI Hub 사진 나누기
comp_names = {p.name for p in (ROOT / "data/processed/team_baseline_yolo/images/val").iterdir()}
comp_ids = {i for i, p in enumerate(val_imgs) if p.name in comp_names}
groups = {"전체": set(range(len(val_imgs))), "대회 사진": comp_ids,
          "AI Hub 사진": {i for i in range(len(val_imgs)) if i not in comp_ids}}

RAW = dict(conf=0.001, iou=0.7, max_det=300, device="mps", stream=True, verbose=False, batch=1)

def post(rows, minimum=0.25, dedupe=True, limit=4):
    """B 후처리. rows는 점수 높은 순 [(코드, 점수, xyxy)]"""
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

def predict(model, paths, chunk=16, **opt):
    """사진별 후보 [(코드, 점수, 잘린 xyxy)] 점수 높은 순. 메모리 부족 방지로 16장씩 나눠 예측"""
    out = []
    for start in range(0, len(paths), chunk):
        for r in model.predict(source=[str(p) for p in paths[start:start + chunk]], **{**RAW, **opt}):
            H, W = r.orig_shape
            rows = [(idx2code[int(c)], s, (max(0, x1), max(0, y1), min(W, x2), min(H, y2)))
                    for (x1, y1, x2, y2), c, s in zip(r.boxes.xyxy.tolist(), r.boxes.cls.tolist(), r.boxes.conf.tolist())]
            out.append(sorted(rows, key=lambda t: -t[1]))
    gc.collect(); torch.mps.empty_cache()
    return out

def report(name, preds, extra=""):
    """preds: [(사진 번호, 코드, 점수, xyxy)] → 그룹별 mAP@0.75–0.95 (괄호는 IoU 0.95)"""
    line = []
    for g, ids in groups.items():
        m = metric.evaluate([x for x in truth if x[0] in ids], [p for p in preds if p[0] in ids])
        line.append(f"{g} {len(ids)}장 {mean(m.values()):.5f} (0.95: {m[0.95]:.5f})")
    print(f"{name:10s} | " + " | ".join(line) + f" | 박스 {len(preds):,} {extra}", flush=True)

print(f"검증 {len(val_imgs)}장 · 정답 {len(truth)}박스 · 대회 사진 {len(comp_ids)}장 · 클래스 {len(idx2code)}종")


# ## 1. 예측 해상도만 바꾸기 (학습 없음)
# - 원본 사진 약 976×1280. 640은 원본을 절반 정도로 줄여 넣음 → 800 · 960은 덜 줄여서 경계를 더 많은 픽셀로 봄
# - 같은 모델(640으로 학습), 같은 검증 855장, 같은 B 후처리, 같은 평가 코드
# - 오르면: 큰 사진이 박스 정밀도에 도움 → 그 크기로 제출 또는 960 학습 후보
# - 떨어지면: 640 크기 알약에 익숙한 모델이라 그럴 수 있음 → "예측만 키우기는 안 됨"까지만 결론
# - 참고: 01에서 대회 사진만으로 **학습부터 960**으로 했을 때 +1.50%p (56종 시절)

# In[2]:


# ── 1. 예측 해상도 640 · 800 · 960 비교 (last.pt, 검증 855장) ──
model = YOLO(str(W_DIR / "last.pt"))
res_preds = {}
for size in (640, 800, 960):
    t0 = time.time()
    raw = predict(model, val_imgs, imgsz=size)
    res_preds[size] = [(i, c, s, box) for i, rows in enumerate(raw) for c, s, box in post(rows)]
    report(str(size), res_preds[size], f"| {time.time() - t0:.0f}초")


# ## 2. 틀린 원인 나누기 (학습 없음)
# - 1번의 640 예측을 재사용해 정답 박스마다 정확(IoU≥0.95) · 경계 어긋남 · 종류 혼동 · 못 찾음으로 분류
# - 종류 혼동이 많으면 → 박스를 잘라 종류만 다시 분류(ConvNeXt-Tiny)가 후보
# - 경계 어긋남이 대부분이면 → 박스 정밀도 문제 → 구조가 다른 탐지 모델을 WBF로 더하는 쪽이 후보

# In[3]:


# ── 2. 틀린 원인 나누기: 경계 vs 종류 혼동 vs 못 찾음 (640 예측 재사용, 학습 없음) ──
from collections import Counter, defaultdict

P = defaultdict(list)
for i, c, s, b in res_preds[640]:
    P[i].append((c, b))

for g, ids in groups.items():
    kind, confused = Counter(), Counter()
    for i, c, b in truth:
        if i not in ids:
            continue
        cands = [(metric.box_iou(b, pb), pc) for pc, pb in P[i]]
        same = max((iou for iou, pc in cands if pc == c), default=0)    # 같은 종류 중 가장 잘 맞는 박스
        best = max(cands, default=(0, None))                             # 종류 무관 가장 잘 맞는 박스
        if same >= 0.95:   kind["정확 (IoU≥0.95)"] += 1
        elif same >= 0.75: kind["경계 조금 어긋남 (0.75~0.95)"] += 1
        elif same >= 0.5:  kind["경계 많이 어긋남 (0.5~0.75)"] += 1
        elif best[0] >= 0.5:
            kind["종류 혼동 (위치 맞음·클래스 틀림)"] += 1; confused[(c, best[1])] += 1
        else:              kind["못 찾음"] += 1
    total = sum(kind.values())
    print(f"[{g}] 정답 {total}박스")
    for k, n in kind.most_common():
        print(f"   {k:28s} {n:5d}  ({n/total:.2%})")
    if confused:
        print("   헷갈린 쌍 (정답 → 예측):", confused.most_common(5))


# ## 3. 앙상블 준비
# - **합치는 대상:** 팀 최고 0.99948 = YOLO11s(Hoya-00님, 0.99919) + Faster R-CNN H2(소라님, 0.99780), WBF 2:1 · iou 0.55 (소라님 직접 구현 `wbf()`)
# - **소라님 자료:** PR #30 `ensemble_raw/`(test 예측 CSV 2개 · 재현 코드 · README), H2 가중치·추론 코드·학습 사진 목록(드라이브 → `~/Downloads/H2_weights_and_config`)
# - **Hoya-00님 자료:** `~/Downloads/pill118_team` (epoch32.pt = 33번째 에포크, sha256 확인 · epoch24.pt · 학습 목록 `config/118/split.json`)
# - **검증 사진:** 우리 val 855장에서 YOLO 학습(234장 겹침)과 H2 학습(476장 겹침) 사진을 뺀 **360장**(대회 44 + AI Hub 316: TS_8·TS_5·TS_7). RT-DETR은 우리 train으로 학습하므로 세 모델 모두 처음 보는 사진
# - 1·2번 결과를 덮어쓰지 않도록 360장 정답은 `truth360`에 따로 둔다

# In[5]:


# ── 3. 앙상블 준비: 소라님 자료(PR #30) · 0.99948 재현 · 검증 360장 ──
import csv, subprocess, sys, yaml
from ultralytics import RTDETR

torch.set_num_threads(4)                                   # RT-DETR 학습(MPS)과 CPU를 나눠 쓰기
OUT    = ROOT / "data/ensemble";  OUT.mkdir(exist_ok=True)
SORA   = OUT / "sora";            SORA.mkdir(exist_ok=True)
H2_DIR = Path.home() / "Downloads/H2_weights_and_config"   # 소라님 드라이브 자료
TEAM   = Path.home() / "Downloads/pill118_team"            # Hoya-00님 패키지
TEST   = ROOT / "data/raw/test_images"
RT_RUN = ROOT / "data/runs/june_rtdetr_l_118"

def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
    return mod

# 소라님 자료: PR #30 브랜치(experiment/frcnn-aihub)의 ensemble_raw/ 받아오기
subprocess.run(["git", "fetch", "origin", "experiment/frcnn-aihub"], cwd=ROOT, check=True, capture_output=True)
for f in ["README.md", "h2_test_raw.csv", "yolo_test_used.csv", "reproduce_yh.py"]:
    blob = subprocess.run(["git", "show", f"origin/experiment/frcnn-aihub:ensemble_raw/{f}"],
                          cwd=ROOT, check=True, capture_output=True).stdout
    (SORA / f).write_bytes(blob)
yh = load_module("reproduce_yh", SORA / "reproduce_yh.py")        # 소라님 wbf() 그대로 사용

# 0.99948 재현: CSV 2개 → WBF 2:1 (README 기준 4,305행)
r = subprocess.run([sys.executable, str(SORA / "reproduce_yh.py"), "--out", str(SORA / "yh_reproduced.csv")],
                   capture_output=True, text=True, check=True)
print("0.99948 재현:", r.stdout.strip())

# 세 모델 모두 처음 보는 검증 사진: 우리 val 855 − YOLO 학습 − H2 학습
split = json.load(open(TEAM / "config/118/split.json"))
yolo_train = set(split["team_train"]) | set(split["external_train"]) | set(split["added_train"])
h2_train = {row["file_name"] for row in csv.DictReader(open(H2_DIR / "h2_train_images.csv", encoding="utf-8-sig"))}
val   = [p for p in val_imgs if p.name not in yolo_train and p.name not in h2_train]
names = [p.name for p in val]
comp  = {n for n in names if n in comp_names}
print(f"우리 val {len(val_imgs)}장 · YOLO 학습과 겹침 {sum(p.name in yolo_train for p in val_imgs)} · "
      f"H2 학습과 겹침 {sum(p.name in h2_train for p in val_imgs)} → {len(names)}장 = 대회 {len(comp)} + AI Hub {len(names) - len(comp)}")

truth360 = []
for p in val:
    W, H = Image.open(p).size
    for line in (DATA / "labels/val" / f"{p.stem}.txt").read_text().splitlines():
        if line.strip():
            c, cx, cy, w, h = map(float, line.split())
            truth360.append((p.name, idx2code[int(c)], ((cx - w/2) * W, (cy - h/2) * H, (cx + w/2) * W, (cy + h/2) * H)))

def post_b(rows, minimum=0.25, limit=4, dup=0.7):
    """B 후처리 ([코드, 점수, x1, y1, x2, y2] 형식): 0.25 이상 · 클래스 무관 IoU 0.7 초과 중복 제거 · 최대 4개 · 없으면 최고점 1개"""
    kept = []
    for row in rows:
        if row[1] < minimum: break
        if any(metric.box_iou(row[2:], k[2:]) > dup for k in kept): continue
        kept.append(row)
        if len(kept) == limit: break
    return kept or rows[:1]

GROUPS = {"전체": set(names), "대회": comp, "AI Hub": set(names) - comp}

def score(preds, label, base=None):
    """preds: {파일명: [[코드, 점수, x1, y1, x2, y2]]} → 그룹별 mAP@0.75–0.95 (괄호는 IoU 0.95).
    base(다른 score 결과)를 주면 그룹별 차이도 출력. 반환: {그룹: 점수}"""
    res, parts = {}, []
    for g, ids in GROUPS.items():
        m = metric.evaluate([t for t in truth360 if t[0] in ids],
                            [(n, c, s, tuple(b)) for n, rows in preds.items() if n in ids for c, s, *b in rows])
        res[g] = mean(m.values())
        diff = f" [{res[g] - base[g]:+.5f}]" if base else ""
        parts.append(f"{g} {res[g]:.5f}{diff} (0.95: {m[0.95]:.5f})")
    print(f"{label:24s} | " + " | ".join(parts), flush=True)
    return res

print(f"정답 {len(truth360)}박스")


# ## 4. RT-DETR 학습 (이 노트북에서 밤새 실행)
# - **모델:** RT-DETR-L (트랜스포머 기반, NMS 없이 박스 예측), COCO 사전학습 `rtdetr-l.pt`, 118종
# - **MPS 속도 시험:** 221장 1에포크 → 오류·OOM 없음, 메모리 12GB. 모자이크 켠 상태에서 반복당 2.2초 → 4,000장 에포크당 약 18.5분
# - **데이터 4,000장** (seed 0): 대회 train 180장 전부 + 클래스마다 최소 30장 + 나머지 무작위. 전체 11,065장은 에포크당 약 76분이라 밤새 10에포크밖에 못 돌아서 줄임
# - **설정:** 640 · 35에포크 · batch 8 · AdamW lr 1e-4(RT-DETR 공식) · 좌우 반전 끔(06 YOLO와 같게) · 에포크마다 저장 · 학습 중 검증 끔(검증은 7번에서 우리 평가 코드로)
# - **실행:** 4-1 셀이 아침까지 돈다(약 11시간). 그동안 이 노트북의 다른 셀은 실행할 수 없음. VS Code를 닫거나 Mac이 잠들면 멈추므로 터미널에서 `caffeinate -dimsu`를 켜 두고 뚜껑을 열어 둔다. 끊기면 4-1 맨 아래 주석의 `resume`으로 이어서 학습
# - 처음엔 터미널에서 시작했으나(1에포크 393/500에서 중지, 로그 `data/runs/rtdetr_train_terminal_aborted.log`) 코드와 진행을 노트북에 남기기 위해 여기서 다시 시작

# In[12]:


# ── 4-1. RT-DETR 학습 (이 셀이 아침까지 실행됨: 35에포크 × 약 18.5분) ──
import gc, os, random
from collections import defaultdict

def rt_status():
    """학습 진행: (끝난 에포크 수, 전체 에포크 수, 완료 여부) — results.csv 기준"""
    res = RT_RUN / "results.csv"
    n = len(res.read_text().strip().splitlines()) - 1 if res.exists() else 0
    total = yaml.safe_load(open(RT_RUN / "args.yaml"))["epochs"] if (RT_RUN / "args.yaml").exists() else 0
    return n, total, bool(total) and n >= total and (RT_RUN / "weights/last.pt").exists()

# 앞 섹션에서 올린 모델을 메모리에서 내림 (06처럼 MPS 메모리 부족이 나지 않게)
for v in ("model", "h2_model"):
    globals().pop(v, None)
gc.collect(); torch.mps.empty_cache()
torch.set_num_threads(os.cpu_count())                 # 3번에서 4로 줄였던 CPU 스레드를 원래대로

# 학습 사진 약 4,000장 (seed 0): 대회 train 전부 + 클래스마다 최소 30장 + 나머지 무작위
imgs = sorted((DATA / "images/train").iterdir())
comp_train = {p.name for p in (ROOT / "data/processed/team_baseline_yolo/images/train").iterdir()}
random.seed(0)
by_cls = defaultdict(list)
for p in imgs:
    for line in (DATA / "labels/train" / f"{p.stem}.txt").read_text().splitlines():
        if line.strip():
            by_cls[line.split()[0]].append(p)
pick = {p for p in imgs if p.name in comp_train}
for c, ps in sorted(by_cls.items()):
    pick.update(random.sample(ps, min(30, len(ps))))
rest = sorted(set(imgs) - pick)
pick.update(random.sample(rest, max(0, 4000 - len(pick))))
(DATA / "train_4k.txt").write_text("\n".join(str(p) for p in sorted(pick)) + "\n")
cfg = yaml.safe_load(open(DATA / "data.yaml")); cfg["train"] = str(DATA / "train_4k.txt")
yaml.safe_dump(cfg, open(DATA / "data_rtdetr_4k.yaml", "w"), allow_unicode=True, sort_keys=False)
print(f"학습 {len(pick)}장 · 대회 {sum(p.name in comp_train for p in pick)}장 · "
      f"클래스 {len({c for c, ps in by_cls.items() if set(ps) & pick})}/{len(cfg['names'])}종 · "
      f"검증 360장과 겹침 {len({p.name for p in pick} & set(names))}")

RTDETR("rtdetr-l.pt").train(
    data=str(DATA / "data_rtdetr_4k.yaml"), imgsz=640, epochs=35, batch=8, device="mps",
    optimizer="AdamW", lr0=0.0001,                    # RT-DETR 공식 설정
    fliplr=0.0,                                       # 06 YOLO와 같게 (알약 글자 좌우 반전 방지)
    val=False, save_period=1, seed=0,                 # 검증은 7번에서, 에포크마다 저장
    project=str(ROOT / "data/runs"), name="june_rtdetr_l_118", exist_ok=False,
)
# 중간에 끊겼을 때 이어서 학습:
# RTDETR(str(RT_RUN / "weights/last.pt")).train(resume=True)


# In[13]:


# ── 4-2. 학습 결과 기록 (학습이 끝난 뒤 실행) ──
n, total, done = rt_status()
print(f"끝난 에포크 {n}/{total} · 완료 {done} · 저장된 에포크 가중치 {len(list((RT_RUN / 'weights').glob('epoch*.pt')))}개")
with open(RT_RUN / "results.csv") as f:
    rows = list(csv.DictReader(f))
for row in rows[::5] + rows[-1:]:                     # 5에포크마다 + 마지막 손실
    row = {k.strip(): v for k, v in row.items()}
    print(f"에포크 {int(row['epoch']):2d} | giou {float(row['train/giou_loss']):.4f} · cls {float(row['train/cls_loss']):.4f} · "
          f"l1 {float(row['train/l1_loss']):.4f} | 누적 {float(row['time']) / 3600:.1f}시간")


# ## 5. YOLO 재현 (Hoya-00님 모델, CPU)
# - 0.99948에 들어간 YOLO 입력(`yolo_test_used.csv`)은 원본이 아니라 Hoya-00님 0.99919 제출 CSV 그대로: **epoch33 점수 + epoch24·33 좌표 평균**, B 후처리 상태
# - 같은 방식으로 360장 예측을 만든다: epoch33·24 각각 예측(conf 0.001 · NMS 0.7 · 300개) → B 후처리 → 33 박스마다 같은 클래스 24 박스(IoU ≥ 0.5)와 좌표 1:1 평균
# - **재현 확인:** test 842장에서도 똑같이 만들어 `yolo_test_used.csv`와 박스 짝·좌표 차이를 비교. 짝 못 찾음 0, 좌표 차이 1px 미만이면 같은 방식으로 본다 (원본은 CUDA, 여기는 CPU라 아주 작은 차이는 남을 수 있음)

# In[7]:


# ── 5. YOLO 재현: Hoya-00님 epoch33·24 → B 후처리 → 좌표 평균 (CPU) ──
def yolo_raw(weights, paths):
    """{파일명: [[코드, 점수, x1, y1, x2, y2]]} 점수 높은 순. 클래스 이름 'K-000250' → 250"""
    m = YOLO(str(weights)); out = {}
    for r in m.predict(source=[str(p) for p in paths], imgsz=640, conf=0.001, iou=0.7, max_det=300,
                       device="cpu", stream=True, verbose=False, batch=1):
        H, W = r.orig_shape
        rows = [[int(m.names[int(c)][2:]), s, max(0, x1), max(0, y1), min(W, x2), min(H, y2)]
                for (x1, y1, x2, y2), c, s in zip(r.boxes.xyxy.tolist(), r.boxes.cls.tolist(), r.boxes.conf.tolist())]
        out[Path(r.path).name] = sorted(rows, key=lambda t: -t[1])
    return out

def average_24_33(r33, r24):
    """33 박스마다 같은 클래스 24 박스 중 IoU 최대(≥0.5)와 좌표 1:1 평균. 점수·클래스는 33 그대로"""
    out = []
    for c, s, *b in r33:
        iou, o = max(((metric.box_iou(b, o[2:]), o) for o in r24 if o[0] == c), key=lambda t: t[0], default=(0, None))
        out.append([c, s, *([(u + v) / 2 for u, v in zip(b, o[2:])] if iou >= 0.5 else b)])
    return out

def yolo_used(paths):
    p33 = yolo_raw(TEAM / "models/epoch32.pt", paths)              # 파일명 32 = 33번째 에포크 (sha256 확인)
    p24 = yolo_raw(TEAM / "reference/02/weights/epoch24.pt", paths)
    return {k: average_24_33(post_b(p33[k]), post_b(p24[k])) for k in p33}

t0 = time.time()
yolo_val  = yolo_used(val)
yolo_test = yolo_used(sorted(TEST.iterdir()))
json.dump(yolo_val, open(OUT / "yolo_used_val360.json", "w"))
print(f"YOLO 예측 360장 + test {len(yolo_test)}장 · {time.time() - t0:.0f}초")

# 재현 확인: test에서 0.99948에 실제로 들어간 YOLO 입력과 비교
ref = {}
for row in csv.DictReader(open(SORA / "yolo_test_used.csv")):
    ref.setdefault(row["file_name"], []).append([int(row["category_id"]), float(row["score"]),
                                                 *(float(row[k]) for k in ("x1", "y1", "x2", "y2"))])
diffs, unmatched = [], 0
for name, rows in ref.items():
    for c, s, *b in rows:
        iou, m = max(((metric.box_iou(b, m[2:]), m) for m in yolo_test.get(name, []) if m[0] == c),
                     key=lambda t: t[0], default=(0, None))
        if iou < 0.5: unmatched += 1
        else:         diffs.append(max(abs(u - v) for u, v in zip(b, m[2:])))
diffs.sort()
print(f"내 재현 {sum(map(len, yolo_test.values()))}박스 vs 0.99948 입력 {sum(map(len, ref.values()))}박스 · 짝 못 찾음 {unmatched} · "
      f"좌표 차이 중앙값 {diffs[len(diffs)//2]:.3f}px · 95% {diffs[int(len(diffs)*0.95)]:.3f}px · 최대 {diffs[-1]:.3f}px")


# ## 6. H2 예측 (소라님 Faster R-CNN, CPU)
# - 소라님 `predict_h2.py`의 `load_model`·`predict`를 그대로 사용 (mobilenet_v3 FPN, 115종, 입력 크기 torchvision 기본 800~1333)
# - `h2_test_raw.csv`와 같은 조건: 점수 0.001 이상, 사진당 최대 100개, 클래스 무관 NMS 없음 → **원본 그대로** WBF에 넣는다 (0.99948과 같은 방식)
# - H2에 없는 3종은 WBF에서 YOLO·RT-DETR 박스가 그대로 남으므로 문제없음

# In[8]:


# ── 6. H2 예측: 소라님 predict_h2.py 그대로 (원본, CPU) ──
h2 = load_module("predict_h2", H2_DIR / "predict_h2.py")
h2_model, label_to_cat = h2.load_model(torch.device("cpu"))
t0 = time.time()
h2_val = {p.name: h2.predict(h2_model, label_to_cat, p, torch.device("cpu")) for p in val}
json.dump(h2_val, open(OUT / "h2_raw_val360.json", "w"))
print(f"H2 {len(h2_val)}장 · {time.time() - t0:.0f}초 · 박스 {sum(map(len, h2_val.values())):,}")


# ## 7. 기준 점수 → RT-DETR 확인 → 합치기
# - **기준 (오늘 밤):** 360장에서 YOLO 단독 · H2 단독 · YOLO+H2 2:1(= 0.99948 조합)
# - **1단계 (학습 후):** RT-DETR 단독 vs H2 단독. H2는 단독으로 YOLO보다 약했지만(Kaggle 0.99780 vs 0.99919) 합치면 점수를 올렸음 → **RT-DETR이 H2 수준이면 합칠 가치 있음**, 확실히 낮으면 여기서 끝(0.99948 유지)
# - **2단계 (학습 후):** YOLO 2 : H2 1 : RT-DETR r (r = 0.25 · 0.5 · 1 · 1.5), 소라님 `wbf()` 그대로
# - **제출 기준:** 0.99948 조합보다 전체가 오르고, **대회 44장과 AI Hub 316장이 같은 방향**일 때만 (오늘 제출은 2회)
# - RT-DETR 셀은 학습이 끝나기 전에 실행하면 덜 학습된 점수가 기록되지 않도록 멈춘다

# **기준 결과 (360장):** YOLO 0.96896 · H2 0.94494 · YOLO+H2 2:1 **0.98370** (IoU 0.95: 0.96697). 합치면 각 단독보다 크게 오름 → 경계 보완 효과 확인. 대회 44장은 0.99340으로 천장 근처
# **주의:** AI Hub 316장(TS_5·7·8)은 H2가 학습하지 않은 묶음이고 RT-DETR은 같은 묶음의 다른 조합을 학습함 → RT-DETR에 유리할 수 있음. 판단은 AI Hub 상승 + 대회 비하락, 제출은 작은 비율부터

# In[9]:


# ── 7-1. 기준 점수 (360장) ──
score(yolo_val, "YOLO 단독 (24·33)")
h2_alone = score(h2_val, "H2 단독 (원본)")
score({n: post_b(h2_val[n]) for n in names}, "H2 단독 (B 후처리)")
yh_base = score({n: yh.wbf([yolo_val[n], h2_val[n]], [2.0, 1.0]) for n in names}, "YOLO+H2 2:1 (0.99948)")


# In[21]:


# ── 7-2. RT-DETR 확인 → 합치기 (학습이 끝난 뒤에만 실행) ──
RATIOS = [0.25, 0.5, 1.0, 1.5]                                    # YOLO 2 : H2 1 : RT-DETR r

def rtdetr_raw(model, paths):
    """원본 예측 (conf 0.001, 최대 300개, NMS 없음). 클래스 번호 → K-코드는 우리 class_map.
    한 장씩 예측: 경로 리스트를 통째로 넘기면 batch=1이어도 전체가 한 배치로 묶여 MPS 메모리 부족 (test 842장 → 10.5GB)"""
    out = {}
    for p in paths:
        r = model.predict(source=str(p), imgsz=640, conf=0.001, max_det=300, device="mps", verbose=False)[0]
        H, W = r.orig_shape
        rows = [[idx2code[int(c)], s, max(0, x1), max(0, y1), min(W, x2), min(H, y2)]
                for (x1, y1, x2, y2), c, s in zip(r.boxes.xyxy.tolist(), r.boxes.cls.tolist(), r.boxes.conf.tolist())]
        out[Path(p).name] = sorted(rows, key=lambda t: -t[1])
    gc.collect(); torch.mps.empty_cache()
    return out

n, total, done = rt_status()
if not done:
    print(f"학습 중 ({n}/{total} 에포크) — 끝난 뒤 다시 실행하세요.")
else:
    t0 = time.time()
    rt_model = RTDETR(str(RT_RUN / "weights/last.pt"))
    rt_val  = rtdetr_raw(rt_model, val)
    rt_test = rtdetr_raw(rt_model, sorted(TEST.iterdir()))
    json.dump(rt_val, open(OUT / "rtdetr_raw_val360.json", "w"))
    json.dump(rt_test, open(OUT / "rtdetr_raw_test.json", "w"))
    print(f"RT-DETR 예측 360장 + test {len(rt_test)}장 · {time.time() - t0:.0f}초\n")

    print("[1단계] 단독 비교 — [ ]는 H2 단독 대비")
    score(rt_val, "RT-DETR 단독 (원본)", h2_alone)
    score({n: post_b(rt_val[n]) for n in names}, "RT-DETR 단독 (B 후처리)", h2_alone)

    print("\n[2단계] 합치기 — [ ]는 YOLO+H2 2:1(0.99948 조합) 대비")
    score({n: yh.wbf([yolo_val[n], h2_val[n]], [2.0, 1.0]) for n in names}, "YOLO+H2 2:1 (0.99948)")
    for r in RATIOS:
        score({n: yh.wbf([yolo_val[n], h2_val[n], rt_val[n]], [2.0, 1.0, r]) for n in names}, f"YOLO+H2+RT 2:1:{r}", yh_base)


# In[23]:


# 7-3. RT-DETR를 B 후처리한 뒤 합치기 (CSV 크기를 0.99948 파일 수준으로) — 원본 입력과 비교
rt_val_b = {n: post_b(rt_val[n]) for n in names}
for r in [0.1, 0.25, 0.5]:
    raw = score({n: yh.wbf([yolo_val[n], h2_val[n], rt_val[n]], [2.0, 1.0, r]) for n in names}, f"RT 원본 2:1:{r}", yh_base)
    score({n: yh.wbf([yolo_val[n], h2_val[n], rt_val_b[n]], [2.0, 1.0, r]) for n in names}, f"RT B후처리 2:1:{r}", yh_base)


# ## 8. test 후보 CSV
# - YOLO 입력 `yolo_test_used.csv` + H2 원본 `h2_test_raw.csv` (0.99948과 같은 파일) + RT-DETR test 원본
# - `reproduce_yh.py`와 같은 형식·반올림 (x, y, w, h 정수, 점수 소수 4자리, w·h가 0이면 버림)
# - 비율별로 `data/submissions/june_yh_rtdetr_2_1_{r}.csv` 생성. **제출은 7-2에서 기준을 넘은 비율만**

# In[22]:


# ── 8. test 후보 CSV (reproduce_yh.py와 같은 형식·반올림) ──
if not rt_status()[2]:
    print("학습 중 — 7-2를 먼저 실행하세요.")
else:
    yolo_t, h2_t = yh.load(SORA / "yolo_test_used.csv"), yh.load(SORA / "h2_test_raw.csv")
    rt_t = {Path(k).stem: v for k, v in rt_test.items()}                 # '1.png' → '1' (Kaggle image_id)
    assert set(yolo_t) == set(h2_t) == set(rt_t), "test 이미지 id가 다릅니다"
    for r in RATIOS:
        rows = []
        for key in sorted(yolo_t, key=int):
            for c, s, x1, y1, x2, y2 in yh.wbf([yolo_t[key], h2_t[key], rt_t[key]], [2.0, 1.0, r]):
                w, h = int(round(x2 - x1)), int(round(y2 - y1))
                if s >= 0.001 and w > 0 and h > 0:
                    rows.append([int(key), c, int(round(x1)), int(round(y1)), w, h, round(s, 4)])
        path = ROOT / f"data/submissions/june_yh_rtdetr_2_1_{r}.csv"
        with path.open("w", newline="", encoding="utf-8") as f:
            wr = csv.writer(f)
            wr.writerow(["annotation_id", "image_id", "category_id", "bbox_x", "bbox_y", "bbox_w", "bbox_h", "score"])
            wr.writerows([i] + row for i, row in enumerate(rows, 1))
        print(f"{path.name}: {len(rows)}행 · 이미지 {len({row[0] for row in rows})}장")


# In[24]:


# 8-2. 제출 후보: RT-DETR B 후처리 후 합치기 (0.99948 파일과 같은 크기·형식)
rt_t_b = {Path(k).stem: post_b(v) for k, v in rt_test.items()}
for r in [0.25, 0.5]:
    rows = []
    for key in sorted(yolo_t, key=int):
        for c, s, x1, y1, x2, y2 in yh.wbf([yolo_t[key], h2_t[key], rt_t_b[key]], [2.0, 1.0, r]):
            w, h = int(round(x2 - x1)), int(round(y2 - y1))
            if s >= 0.001 and w > 0 and h > 0:
                rows.append([int(key), c, int(round(x1)), int(round(y1)), w, h, round(s, 4)])
    path = ROOT / f"data/submissions/june_yh_rtdetrB_2_1_{r}.csv"
    with path.open("w", newline="", encoding="utf-8") as f:
        wr = csv.writer(f)
        wr.writerow(["annotation_id", "image_id", "category_id", "bbox_x", "bbox_y", "bbox_w", "bbox_h", "score"])
        wr.writerows([i] + row for i, row in enumerate(rows, 1))
    print(f"{path.name}: {len(rows)}행 · 이미지 {len({row[0] for row in rows})}장 · 사진당 최대 {max(Counter(row[0] for row in rows).values())}개")


# ### 결과 (12/15)
# - **RT-DETR 단독:** 360장 전체 0.98239로 H2(0.94494)보다 높음. 단 대회 44장은 0.98563으로 H2(0.99340)·YOLO(0.99173)보다 낮음 → AI Hub 쪽 강세는 RT-DETR가 TS_5/7/8 묶음을 학습한 영향일 수 있음
# - **합치기:** 2:1:0.25까지는 대회 44장 그대로(0.99340), AI Hub +0.0032. 비율 1.0 이상은 대회·AI Hub 모두 떨어짐 → RT-DETR는 작은 가중치로만
# - **RT-DETR 원본 그대로 합치면** CSV가 21만 행 (0.99948은 4,305행) → B 후처리 후 합치기로 바꿈 (점수 차이 작고, 비율에 덜 민감)
# - **제출 후보:** `june_yh_rtdetrB_2_1_0.25.csv` (4,238행) → 그다음 `june_yh_rtdetrB_2_1_0.5.csv`
# - **주의:** 대회 44장에서는 차이가 0이라, 캐글(대회 사진) 점수가 오른다는 근거는 아직 없음

# ## 9. 박스 편향 측정 · 오프셋 보정
# 남은 오차는 IoU 0.95 경계 오차 → 0.99957 조합 박스가 정답보다 **한쪽으로 일정하게** 어긋나 있으면, 변마다 오프셋만 더해 점수를 올릴 수 있는지 확인한다. 학습 없음.

# In[25]:


# ── 9. 박스 편향 측정 · 오프셋 보정 (0.99957 조합 = YOLO+H2+RT-DETR(B) 2:1:0.25) ──
# 정답과 같은 클래스·IoU 최대(≥0.5) 예측 박스를 짝지어, 변마다 (예측 − 정답) px를 잰다.
# 대회 train 180장은 세 모델이 학습한 사진이라 편향이 작게 보일 수 있음 → 방향이 같은지만 참고
import numpy as np

def labels_of(paths, split):
    out = []
    for p in paths:
        W, H = Image.open(p).size
        for line in (DATA / f"labels/{split}" / f"{p.stem}.txt").read_text().splitlines():
            if line.strip():
                c, cx, cy, w, h = map(float, line.split())
                out.append((p.name, idx2code[int(c)], ((cx - w/2) * W, (cy - h/2) * H, (cx + w/2) * W, (cy + h/2) * H)))
    return out

def combo(yv, hv, rv):                                      # 0.99957 제출과 같은 방식
    return {n: yh.wbf([yv[n], hv[n], post_b(rv[n])], [2.0, 1.0, 0.25]) for n in yv}

def side_diffs(preds, truths):
    """[(dx1, dy1, dx2, dy2, IoU)] — 정답마다 같은 클래스 IoU 최대 박스"""
    d = []
    for n, c, t in truths:
        iou, b = max(((metric.box_iou(t, r[2:]), r[2:]) for r in preds.get(n, []) if r[0] == c), key=lambda x: x[0], default=(0, None))
        if iou >= 0.5:
            d.append((b[0] - t[0], b[1] - t[1], b[2] - t[2], b[3] - t[3], iou))
    return np.array(d)

def show(label, d):
    m, med = d[:, :4].mean(0), np.median(d[:, :4], 0)
    print(f"{label:22s} {len(d):4d}박스 | 평균 x1 {m[0]:+.2f} y1 {m[1]:+.2f} x2 {m[2]:+.2f} y2 {m[3]:+.2f} | "
          f"중앙값 {med[0]:+.2f} {med[1]:+.2f} {med[2]:+.2f} {med[3]:+.2f} | IoU<0.95 {np.mean(d[:, 4] < 0.95):.1%}")
    return med

# 대회 train 180장 예측 (YOLO·H2 CPU, RT-DETR MPS)
t0 = time.time()
ctrain = [p for p in sorted((DATA / "images/train").iterdir()) if p.name in comp_train]
yolo_ct = yolo_used(ctrain)
h2_ct = {p.name: h2.predict(h2_model if "h2_model" in globals() else h2.load_model(torch.device("cpu"))[0], label_to_cat, p, torch.device("cpu")) for p in ctrain}
rt_ct = rtdetr_raw(rt_model, ctrain)
print(f"대회 train {len(ctrain)}장 예측 · {time.time() - t0:.0f}초\n")

ens_val, ens_ct = combo(yolo_val, h2_val, rt_val), combo(yolo_ct, h2_ct, rt_ct)
truth_ct = labels_of(ctrain, "train")
print("[편향] 예측 − 정답 (px). +면 x1·y1은 안쪽/아래, x2·y2는 바깥쪽")
med_ct  = show("대회 train 180 (학습)", side_diffs(ens_ct, truth_ct))
med_c44 = show("대회 val 44", side_diffs(ens_val, [t for t in truth360 if t[0] in comp]))
med_ah  = show("AI Hub 316", side_diffs(ens_val, [t for t in truth360 if t[0] not in comp]))

def shift(preds, off):
    return {n: [[c, s, x1 - off[0], y1 - off[1], x2 - off[2], y2 - off[3]] for c, s, x1, y1, x2, y2 in rows] for n, rows in preds.items()}

print("\n[보정 효과] 360장 점수 — [ ]는 보정 전 대비")
base = score(ens_val, "보정 전 (0.99957 조합)")
score(shift(ens_val, med_ct), "대회 train 중앙값으로 보정", base)
score(shift(ens_val, med_c44), "대회 val 44 중앙값 (참고·자기검증)", base)


# ### 결과 (12/15)
# - **편향은 있지만 아주 작음:** 세 묶음 모두 박스가 좌우로 살짝 좁음 (x1 +0.2~0.4px 안쪽, x2 −0.2~−0.6px 안쪽). 1px 미만이라 정수 반올림(±0.5px)과 같은 크기
# - **보정하면 오히려 떨어짐:** 대회 train 중앙값으로 보정 → 대회 44 그대로, AI Hub −0.00036. 대회 44 자기값으로 보정해도 −0.00078
# - **대회 사진의 IoU<0.95는 147박스 중 1개(0.7%)뿐** → 남은 손실은 전체가 고르게 어긋나는 게 아니라 **몇 개 박스의 큰 어긋남**
# - **결론:** 오프셋 보정은 쓰지 않음. 1.00에 가까워지려면 일정한 보정이 아니라 틀리는 박스 몇 개를 직접 찾아 원인을 봐야 함

# ## 10. 0.99957 제출 4개 비교 — 같은 박스를 고쳤나?
# 캐글 Submissions에서 받은 0.99957 제출 4개(`data/submissions/0.99957/`)를 0.99948(`yh_reproduced.csv`)과 박스 단위로 비교. 정답 없이 파일끼리만 본다.
# 서로 **다른 박스**를 고쳤다면 합쳐서 더 오를 수 있고, **같은 박스**를 고쳤다면 0.99957이 지금 방식의 한계.

# In[26]:


# ── 10. 0.99957 제출 4개 비교: 0.99948 대비 어떤 박스를 바꿨나 (정답 없이 파일끼리) ──
# 0.99948 박스마다 같은 클래스·IoU 최대 박스를 짝지어 좌표 이동(px 최대값)을 잰다. 1px 넘게 움직인 박스를 "바뀐 박스"로 본다.
def load_sub(path):
    out = {}
    for r in csv.DictReader(open(path)):
        x, y, w, h = (float(r[k]) for k in ("bbox_x", "bbox_y", "bbox_w", "bbox_h"))
        out.setdefault(r["image_id"], []).append((int(r["category_id"]), float(r["score"]), (x, y, x + w, y + h)))
    return out

SUB57 = ROOT / "data/submissions/0.99957"
base_sub = load_sub(SORA / "yh_reproduced.csv")                        # 0.99948
subs = {p.stem: load_sub(p) for p in sorted(SUB57.glob("*.csv"))}

def changes(sub, thr=1.0, top=0.25):
    """0.99948에서 점수 0.25 이상인 박스 중 (사진, 박스 순번) — 1px 넘게 움직였거나 짝이 없는 것"""
    moved, lost = set(), set()
    for img, rows in base_sub.items():
        for j, (c, s, b) in enumerate(rows):
            if s < top: continue
            iou, o = max(((metric.box_iou(b, r[2]), r[2]) for r in sub.get(img, []) if r[0] == c), key=lambda t: t[0], default=(0, None))
            if iou < 0.5: lost.add((img, j))
            elif max(abs(u - v) for u, v in zip(b, o)) > thr: moved.add((img, j))
    return moved, lost

n_base = sum(s >= 0.25 for rows in base_sub.values() for _, s, _ in rows)
ch = {}
print(f"0.99948 기준 박스(점수 0.25 이상) {n_base}개\n")
for k, sub in subs.items():
    moved, lost = changes(sub)
    ch[k] = moved | lost
    print(f"{k:42s} | 1px 넘게 이동 {len(moved):4d} | 짝 없음 {len(lost):2d} | 행 {sum(map(len, sub.values())):,}")

print("\n[겹침] 두 제출이 함께 바꾼 박스 / 둘 중 하나라도 바꾼 박스")
keys = list(ch)
for i in range(len(keys)):
    for j in range(i + 1, len(keys)):
        a, b = ch[keys[i]], ch[keys[j]]
        print(f"{keys[i][:28]:28s} × {keys[j][:28]:28s} | 함께 {len(a & b):4d} / 합 {len(a | b):4d} ({len(a & b) / max(1, len(a | b)):.0%})")


# In[27]:


# 네 제출이 모두 바꾼 박스 — 공통 이득 후보
common = set.intersection(*ch.values())
print(f"네 제출 모두 1px 넘게 바꾼 박스: {len(common)}개")
for img, j in sorted(common, key=lambda t: (int(t[0]), t[1])):
    c, s, b = base_sub[img][j]
    line = f"  사진 {img} · 클래스 {c} · 점수 {s:.3f} · 0.99948 박스 {[round(v) for v in b]} (w{b[2]-b[0]:.0f} h{b[3]-b[1]:.0f})"
    for k, sub in subs.items():
        iou, o = max(((metric.box_iou(b, r[2]), r[2]) for r in sub[img] if r[0] == c), key=lambda t: t[0])
        line += f"\n      {k[:30]:30s} IoU(기준과) {iou:.3f} · 이동 {[round(u - v, 1) for u, v in zip(o, b)]}"
    print(line)
print("\n내 0.25 파일이 1px 넘게 바꾼 박스 8개 중 다른 제출과 함께 바꾼 것:",
      {k[:30]: len(ch['june_yh_rtdetrB_2_1_0.25'] & v) for k, v in ch.items() if k != 'june_yh_rtdetrB_2_1_0.25'})


# ### 결과 (12/15)
# - **1px 넘게 움직인 박스 수는 제각각**(8 · 50 · 95 · 145개)이고 서로 거의 안 겹침(4~11%). 그런데 점수는 넷 다 똑같이 0.99957 → 이 이동들 대부분은 점수에 영향 없음
# - **네 제출이 모두 바꾼 박스는 3개뿐**(사진 808 · 1006 · 1369)이고 방향도 같음: 오른쪽(또는 아래쪽) 변을 1~2px 안쪽으로 → **+0.00009는 이 같은 박스들에서 나온 것으로 보임**
# - H1 조합과 RT-DETR 조합은 **같은 박스를 고쳤음** → 합쳐도 더 오르지 않음. 실제로 JaeYa777님 89번(H1 + RT-DETR 합침)도 0.99957
# - **결론:** 0.99957이 지금 모델들로 낼 수 있는 한계로 보고 마무리. 최종 제출 2개는 방법이 다른 것으로 고르기 (예: Sora님 2:0.5:0.5 + RT-DETR 제출 1개)

# ## 11. 모델들이 같이 틀리는 박스 찾기
# 0.99957에서 멈춘 이유를 보려고, 정답이 있는 360장에서 **YOLO · H2 · RT-DETR · 0.99957 조합이 모두 IoU 0.95 미만**인 정답 박스를 뽑는다.
# - 모델끼리는 서로 일치(IoU ≥ 0.95)하는데 정답과만 다르면 → 라벨 쪽 문제일 가능성
# - 모델끼리도 제각각이면 → 경계가 애매한 경우 (붙은 알약 등)
# - 그림: `data/ensemble/hard_boxes/` (초록 정답 · 파랑 YOLO · 주황 H2 · 보라 RT-DETR · 빨강 조합)

# In[29]:


# ── 11. 모델들이 같이 틀리는 박스 찾기 (360장, 정답 있음) ──
# 정답 박스마다 각 모델의 같은 클래스·IoU 최대 박스(점수 0.1 이상)를 짝지음. 네 모델 모두 IoU < 0.95면 "같이 틀림".
from PIL import ImageDraw
from IPython.display import Image as IPImage, display

MODELS = {"YOLO": yolo_val, "H2": {n: post_b(h2_val[n]) for n in names},
          "RT-DETR": {n: post_b(rt_val[n]) for n in names}, "0.99957 조합": ens_val}
COLORS = {"정답": (0, 200, 0), "YOLO": (30, 100, 255), "H2": (255, 140, 0), "RT-DETR": (170, 0, 220), "0.99957 조합": (230, 0, 0)}

def best(rows, c, t, min_score=0.1):
    return max(((metric.box_iou(t, r[2:]), r[2:]) for r in rows if r[0] == c and r[1] >= min_score), key=lambda x: x[0], default=(0, None))

recs = []
truth_by_img = defaultdict(list)
for n, c, t in truth360: truth_by_img[n].append((c, t))
for n, c, t in truth360:
    m = {k: best(v.get(n, []), c, t) for k, v in MODELS.items()}
    W, H = Image.open(DATA / "images/val" / n).size
    others = [o for oc, o in truth_by_img[n] if o != t]
    gap = min((max(o[0] - t[2], t[0] - o[2], o[1] - t[3], t[1] - o[3]) for o in others), default=999)   # 가장 가까운 다른 알약과의 간격(px, 음수=겹침)
    boxes = [b for _, b in m.values() if b is not None]
    agree = min((metric.box_iou(a, b) for i, a in enumerate(boxes) for b in boxes[i + 1:]), default=0)   # 모델끼리 가장 덜 일치하는 쌍의 IoU
    recs.append(dict(name=n, cls=c, truth=t, m=m, comp=n in comp, w=t[2] - t[0], h=t[3] - t[1], gap=gap, agree=agree,
                     edge=min(t[0], t[1], W - t[2], H - t[3]) < 3))

all_wrong = [r for r in recs if all(iou < 0.95 for iou, _ in r["m"].values())]
print(f"정답 {len(recs)}박스 중 IoU<0.95 — " + " · ".join(f"{k} {sum(r['m'][k][0] < 0.95 for r in recs)}" for k in MODELS)
      + f" · 네 모델 모두 {len(all_wrong)}개 (대회 사진 {sum(r['comp'] for r in all_wrong)})")

label_like = [r for r in all_wrong if r["agree"] >= 0.95]      # 모델끼리는 거의 일치 → 정답과만 다름
mixed      = [r for r in all_wrong if r["agree"] < 0.95]
print(f"\n[분류] 모델끼리 일치(IoU≥0.95)하는데 정답과만 다름: {len(label_like)}개  |  모델끼리도 제각각: {len(mixed)}개")

def summary(group, label):
    if not group: return
    ens = np.array([[b[i] - r["truth"][i] for i in range(4)] for r in group for _, b in [r["m"]["0.99957 조합"]] if b is not None])
    print(f"\n[{label}] {len(group)}개")
    print(f"  조합 IoU 중앙값 {np.median([r['m']['0.99957 조합'][0] for r in group]):.3f} · 박스 크기 중앙값 {np.median([r['w'] for r in group]):.0f}×{np.median([r['h'] for r in group]):.0f}px "
          f"(전체 {np.median([r['w'] for r in recs]):.0f}×{np.median([r['h'] for r in recs]):.0f})")
    print(f"  다른 알약과 5px 이내로 붙음 {sum(r['gap'] < 5 for r in group)} ({sum(r['gap'] < 5 for r in group)/len(group):.0%}, 전체 {sum(r['gap'] < 5 for r in recs)/len(recs):.0%}) · "
          f"사진 가장자리 {sum(r['edge'] for r in group)}")
    if len(ens):
        print(f"  조합 − 정답 (px) 중앙값 x1 {np.median(ens[:,0]):+.1f} y1 {np.median(ens[:,1]):+.1f} x2 {np.median(ens[:,2]):+.1f} y2 {np.median(ens[:,3]):+.1f} · "
              f"가장 크게 어긋난 변 평균 {np.mean(np.abs(ens).max(1)):.1f}px")
    print(f"  많이 나온 클래스: {Counter(r['cls'] for r in group).most_common(5)}")
summary(label_like, "모델끼리 일치 · 정답과만 다름")
summary(mixed, "모델끼리도 제각각")

# 그림: 정답(초록)과 각 모델 박스를 겹쳐 확대 — data/ensemble/hard_boxes/
HB = OUT / "hard_boxes"; HB.mkdir(exist_ok=True)
for f in HB.glob("*.png"): f.unlink()
tiles = []
for k, r in enumerate(sorted(all_wrong, key=lambda r: r["m"]["0.99957 조합"][0])):
    im = Image.open(DATA / "images/val" / r["name"]).convert("RGB")
    t = r["truth"]; pad = 25
    box = (max(0, int(t[0]) - pad), max(0, int(t[1]) - pad), int(t[2]) + pad, int(t[3]) + pad)
    crop = im.crop(box); s = 2 if max(crop.size) < 400 else 1
    crop = crop.resize((crop.width * s, crop.height * s)); d = ImageDraw.Draw(crop)
    def rect(b, col): d.rectangle([(b[0] - box[0]) * s, (b[1] - box[1]) * s, (b[2] - box[0]) * s, (b[3] - box[1]) * s], outline=col, width=2)
    for name, (iou, b) in r["m"].items():
        if b is not None: rect(b, COLORS[name])
    rect(t, COLORS["정답"])
    d.text((4, 4), f"{'COMP' if r['comp'] else 'AIHub'} K{r['cls']} ensIoU {r['m']['0.99957 조합'][0]:.3f} agree {r['agree']:.2f}", fill=(255, 255, 0))
    crop.save(HB / f"{k:02d}_{r['cls']}_{Path(r['name']).stem[:40]}.png"); tiles.append(crop)

# 한 장에 모아 보기 (최대 24개, 4열)
tiles = [t.resize((300, int(300 * t.height / t.width))) for t in tiles[:24]]
cols, rows_h = 4, []
for i in range(0, len(tiles), cols): rows_h.append(max(t.height for t in tiles[i:i + cols]))
sheet = Image.new("RGB", (300 * cols, sum(rows_h)), (40, 40, 40)); y = 0
for ri, i in enumerate(range(0, len(tiles), cols)):
    for j, t in enumerate(tiles[i:i + cols]): sheet.paste(t, (300 * j, y))
    y += rows_h[ri]
sheet.save(HB / "_sheet.png")
print(f"\n그림 {len(all_wrong)}개 → {HB} (초록 정답 · 파랑 YOLO · 주황 H2 · 보라 RT-DETR · 빨강 0.99957 조합)")
display(IPImage(filename=str(HB / "_sheet.png")))


# ### 결과 (12/15)
# - 정답 1,360박스 중 IoU<0.95: YOLO 66 · H2 157 · RT-DETR 49 · 조합 42 → **네 모델 모두 틀린 박스 26개** (대회 사진 1개)
# - **26개 중 18개는 모델끼리 거의 일치하는데 정답과만 다름.** 그림으로 보면 상당수가 **정답 박스 자체가 어긋난 것**: 알약이 없는 빈 곳에 그려진 박스, 알약보다 훨씬 큰 박스, 알약 일부를 잘라 먹은 박스 (AI Hub 라벨 오류)
# - **대회 사진 1개(K-018357, GLT400)도 같은 경우:** 네 모델은 알약 전체를 감싸는데(서로 IoU 0.98), 정답 박스는 알약 아래쪽을 잘라서 IoU 0.87
# - 나머지는 캡슐(K-041149 LCR5, K-012638 CKD)과 큰 알약에서 정답과 몇 px 차이 → 라벨 그리는 기준의 흔들림 수준
# - **결론:** 같이 틀리는 박스는 대부분 **모델이 고칠 수 없는 라벨 쪽 오차**. 테스트에서 남은 0.00043도 같은 종류일 가능성이 높아 **0.99957을 지금 데이터·모델로 낼 수 있는 한계로 보고 마무리**

# In[31]:


# 팀원 제출 중 로컬로 다시 만들 수 있는 것: JaeYa777 54번 = YOLO 24·33 + H2 WBF 2.5:1 (IoU 0.55)
s54 = score({n: yh.wbf([yolo_val[n], h2_val[n]], [2.5, 1.0]) for n in names}, "YOLO+H2 2.5:1 (54번)", yh_base)


# ## 12. 로컬 360장 점수 vs 캐글 퍼블릭 점수 (12/15 정리, 팀 제출 포함)
#
# | 제출 | 누구 | 로컬 전체 | 로컬 대회 44장 | 캐글 퍼블릭 | 캐글 − 로컬 전체 |
# |---|---|---|---|---|---|
# | H2 단독 | Sora | 0.94494 | 0.99340 | 0.99780 | +0.053 |
# | YOLO 단독 | Hoya-00 | 0.96896 | 0.99173 | 0.99919 | +0.030 |
# | YOLO+H2 2:1 | Sora (YH) | 0.98370 | 0.99340 | 0.99948 | +0.016 |
# | 54번 YOLO+H2 2.5:1 | JaeYa777 | 0.98292 | 0.99340 | 0.99919 | +0.016 |
# | +RT-DETR 0.25 (B) | 이준 | 0.98643 | 0.99340 | **0.99957** | +0.013 |
# | +RT-DETR 0.5 (B) | 이준 | 0.98654 | 0.99340 | 0.99919 | +0.013 |
# | YOLO+H2+H1 2:0.5:0.5 | Sora | – | – | **0.99957** | |
# | 63번 YH 2:1 + RT-DETR 31에포크 좌표 10% | JaeYa777 | – | – | **0.99957** | |
# | 89번 YOLO+H2+H1 + RT-DETR 31 합침 | JaeYa777 | – | – | **0.99957** | |
# | 72번 YOLO+H2+H1 2:0.25:0.75 + RT-DETR 31 10% | JaeYa777 | – | – | 0.99915 | |
#
# *YOLO·H2 단독 캐글 점수는 팀원 제출 기준이라 후처리 조건이 로컬과 조금 다를 수 있음.
# – 는 로컬 360장 예측이 없어 못 잰 것 (H1 예측 없음, JaeYa777님 RT-DETR 31에포크와 좌표 반영 방식 미확인)*
#
# - **차이가 일정하지 않음** (+0.013 ~ +0.053) → "로컬 + 얼마 = 캐글" 환산은 불가. 로컬 360장에 라벨 오류가 많은 AI Hub 316장이 섞여 있어 전체적으로 낮게 나옴 (11번)
# - **큰 차이는 방향이 맞음:** H2 < YOLO < YOLO+H2 < +RT 0.25 순서가 로컬·캐글 동일. 54번(2.5:1)도 로컬 −0.00078 · 캐글 −0.00029로 방향 일치
# - **0.0003 이하 차이는 못 맞힘:** 0.25 vs 0.5는 로컬에서 0.5가 +0.00011 높았지만 캐글은 0.25가 +0.00038 높음
# - **대회 44장은 더 이상 판단에 못 씀:** 거의 모든 실험이 0.99340으로 같음 → GLT400 라벨 오류 박스 1개(11번)에서 막혀 있음
# - **0.99957이 네 가지 다른 방법에서 똑같이 나옴** → 같은 박스 3개를 고친 결과 (10번). 72번처럼 비율을 크게 바꾸면 떨어짐
# - **사용법:** 로컬 360장은 "크게 좋아지나 / 나빠지나" 거르는 용도, 0.0001 단위 최종 판단은 캐글 제출로만
