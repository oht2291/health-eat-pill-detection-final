#!/usr/bin/env python
# coding: utf-8

# # 03 · 진단: 로컬 0.98인데 Kaggle은 왜 0.75인가
#
# **원본:** `data_validation.ipynb` 셀 13~16 (진단 A~D) + `Exp01_june_.ipynb` 셀 15~20 (출력 그대로 복사)
# **실행 순서:** 0번(A~C)은 따로, 1~6번은 1번부터 차례로 실행 (뒤 셀이 앞 셀의 변수를 씀).
#
# ## 이 파일에 있는 것
# | 섹션 | 내용 | 결론 |
# |---|---|---|
# | 0-A·B. 홀드아웃 | 학습에 안 쓴 AI Hub 조합으로 채점 | **0.984** → 처음 보는 조합도 잘 맞힘, 과적합 아님 |
# | 0-C. 박스 여백 | 대회 vs AI Hub 박스와 알약 경계 거리 | 중앙값 비슷 → 원인 아님 (평균만 봐서 놓침 → 5·6에서 다시 봄) |
# | 1. 비슷한 사진 찾기 | test ↔ AI Hub 지문(pHash) 비교 | 완전히 같은 장면(거리 0) 쌍 있음 |
# | 2. 진단 E | 같은 장면 test 33장의 예측 | 공유 알약 83% 맞힘 → **누수 영향 작음** |
# | 3. 진단 D | 56종 외 알약·라벨 누락 | 56종 외 0장, 라벨 누락 8장 → 원인 아님 |
# | 4. 진단 F | 같은 자리 중복 예측 | 없음 → 원인 아님 |
# | 5. 진단 G | 대회 박스 vs AI Hub 박스 | IoU 0.95 기준 20% 어긋남 |
# | 6. 진단 H | 어긋난 박스 그림 | **기준 차이 아님.** 양쪽 라벨 오류 + 알약 위치 변화 섞임 |
#
# ## 최종 결론
# - 원인이 **아닌 것:** 위치 부정확, 종류 혼동, 56종 외 알약, 중복 예측, max_det, 박스 그리는 기준 차이
# - 확인된 것: **AI Hub 라벨 오류**(박스 밀림·절반만 감쌈)와 **대회 라벨 오류**(1건, K-019232)
# - 0.98 vs 0.75 차이의 원인은 **아직 열린 문제**
# - 다음: 대회 기준 모델(`june_final_full_s`)로 AI Hub 라벨 오류 후보 찾기
# - ⚠️ test 같은 장면 정보는 **진단에만** 사용, 제출 파일 수정에 쓰지 않음

# ## 0. 홀드아웃 진단: 로컬 0.98이 외운 점수인지 확인

# ### 0-A. 홀드아웃 데이터 만들기 (조합 단위 분리)
#
# 학습에 쓴 조합 2,687개와 겹치지 않는 AI Hub 조합만 골라 검증셋을 만듦.
#
# **결과:** 424장 / 처음 보는 조합 151개 / 박스 1,102개 / 33클래스 → `data/processed/diag_holdout/`

# In[29]:


# ── 진단 A: 학습에 안 쓴 "조합"으로 홀드아웃 검증셋 만들기 (조합 단위 분리) ──
import json, zipfile, re, random, csv
from pathlib import Path
from collections import defaultdict, Counter
import numpy as np, cv2
from PIL import Image

ROOT   = Path("..").resolve()
DL     = ROOT / "data/external/aihub/download"
BASE   = ROOT / "data/processed/team_baseline_yolo"
EXTRA  = ROOT / "data/external/aihub/extra"
MASKED = ROOT / "data/external/aihub/extra_masked"
HOLD   = ROOT / "data/external/aihub/holdout_masked"     # 모델 무관 형식 (팀 공통 검증셋 후보)
HY     = ROOT / "data/processed/diag_holdout"            # YOLO 평가용
PAD, MIN_SIDE, MAX_RATIO, MIN_KEEP, N_MAX = 0.10, 40, 4.0, 2, 500
BANNED = {"TL_2_조합.zip", "TS_2_조합.zip"}
for p in [HOLD, HY]:
    assert not p.exists(), f"이미 있음 → 지우고 다시: {p}"
random.seed(7); np.random.seed(7)

cmap = {int(k): v for k, v in json.load(open(BASE / "class_map.json")).items()}
K2Y  = {v: k for k, v in cmap.items()}
OURS = set(K2Y)
cats = json.load(open(ROOT / "data/processed/team_baseline/train_annotations.json"))["categories"]

def bad_box(b, W, H):
    if len(b) != 4 or b[2] <= 0 or b[3] <= 0: return True
    x, y, w, h = b
    if x < -5 or y < -5 or x + w > W + 5 or y + h > H + 5: return True
    return min(w, h) < MIN_SIDE or max(w / h, h / w) > MAX_RATIO
def expand(b, W, H):
    x, y, w, h = b; px, py = w * PAD + 10, h * PAD + 10
    return int(max(0, x - px)), int(max(0, y - py)), int(min(W, x + w + px)), int(min(H, y + h + py))
def inter(a, b):
    return a[0] < b[2] and b[0] < a[2] and a[1] < b[3] and b[1] < a[3]
def mask_image(img, hide, s=8):                          # 학습 때와 같은 inpainting 가리기
    a = np.asarray(img.convert("RGB")).copy(); H, W = a.shape[:2]
    if not hide: return Image.fromarray(a)
    m = np.zeros((H, W), np.uint8)
    for x0, y0, x1, y1 in hide: m[y0:y1, x0:x1] = 255
    small = cv2.resize(a, (W // s, H // s), interpolation=cv2.INTER_AREA)
    ms = cv2.dilate(cv2.resize(m, (W // s, H // s), interpolation=cv2.INTER_NEAREST), np.ones((3, 3), np.uint8))
    fill = cv2.resize(cv2.inpaint(small, ms, 5, cv2.INPAINT_TELEA), (W, H), interpolation=cv2.INTER_CUBIC).astype(np.float32)
    fill += np.random.normal(0, 2.0, fill.shape)
    alpha = cv2.GaussianBlur(m.astype(np.float32) / 255, (21, 21), 0)[..., None]
    alpha = np.maximum(alpha, (m > 0)[..., None])
    return Image.fromarray(np.clip(a.astype(np.float32) * (1 - alpha) + fill * alpha, 0, 255).astype(np.uint8))

combo_of = lambda s: s.split("_")[0]
used_combos = set()                                       # 학습에 쓴 조합 (대회 + 1단계 + 2단계)
for d in [EXTRA / "train_images", MASKED / "train_images", ROOT / "data/raw/train_images"]:
    used_combos |= {combo_of(p.stem) for p in d.glob("*")}
print("학습에 쓴 조합 수:", len(used_combos))

izips, img_index = {}, {}
for iz in sorted(DL.rglob("[TV]S_*_조합.zip")):
    assert iz.name not in BANNED
    izips[iz.name] = zipfile.ZipFile(iz)
    for m in izips[iz.name].namelist():
        if m.endswith(".png") and not m.endswith("_index.png"):
            img_index[Path(m).stem] = (iz.name, m)

cands = []
for lz in sorted(DL.rglob("[TV]L_*_조합.zip")):
    assert lz.name not in BANNED
    zl = zipfile.ZipFile(lz)
    by_stem = defaultdict(list)
    for n in zl.namelist():
        parts = Path(n).parts
        if n.endswith(".json") and not parts[-1].startswith("._") and "__MACOSX" not in parts and re.fullmatch(r"K-\d{6}", parts[-2]):
            by_stem[Path(n).stem].append(n)
    for stem, jn in by_stem.items():
        codes = {int(c) for c in combo_of(stem).split("-")[1:]}
        if combo_of(stem) in used_combos or stem not in img_index or len(codes & OURS) < MIN_KEEP:
            continue
        if {int(Path(n).parts[-2][2:]) for n in jn} != codes:
            continue
        try:
            docs = [json.loads(zl.read(n)) for n in jn]
        except json.JSONDecodeError:
            continue
        W, H = docs[0]["images"][0]["width"], docs[0]["images"][0]["height"]
        pills, keep, hide, bad = [], [], [], False
        for n, d in zip(jn, docs):
            cid = int(Path(n).parts[-2][2:])
            for a in d["annotations"]:
                if bad_box(a["bbox"], W, H): bad = True; continue
                x, y, w, h = a["bbox"]
                (keep.append((x, y, x + w, y + h)) if cid in OURS else hide.append(expand(a["bbox"], W, H)))
                if cid in OURS: pills.append((cid, a["bbox"]))
        if bad or any(inter(h_, k) for h_ in hide for k in keep):
            continue
        cands.append((stem, lz.name, pills, hide, W, H))

by_combo = defaultdict(list)
for c in cands: by_combo[combo_of(c[0])].append(c)
print(f"홀드아웃 후보: {len(cands)}장 / 조합 {len(by_combo)}개 (모두 학습에 없는 조합)")
combos = sorted(by_combo); random.shuffle(combos)
chosen = []
for cb in combos:                                         # 조합 단위로 통째로 담기
    if len(chosen) >= N_MAX: break
    chosen += by_combo[cb]

for d in [HOLD / "images", HY / "images/val", HY / "labels/val"]:
    d.mkdir(parents=True)
coco_images, coco_anns, manifest, cls_cnt = [], [], [], Counter()
for stem, lzn, pills, hide, W, H in chosen:
    izn, member = img_index[stem]
    with izips[izn].open(member) as f:
        img = mask_image(Image.open(f), hide)
    img.save(HOLD / "images" / f"{stem}.png", compress_level=1)
    img.save(HY / "images/val" / f"{stem}.png", compress_level=1)
    img_id = len(coco_images) + 1
    coco_images.append({"id": img_id, "file_name": f"{stem}.png", "width": W, "height": H})
    lines = []
    for cid, (x, y, w, h) in pills:
        coco_anns.append({"id": len(coco_anns) + 1, "image_id": img_id, "category_id": cid,
                          "bbox": [x, y, w, h], "area": w * h, "iscrowd": 0})
        lines.append(f"{K2Y[cid]} {(x + w / 2) / W:.6f} {(y + h / 2) / H:.6f} {w / W:.6f} {h / H:.6f}")
        cls_cnt[cid] += 1
    (HY / "labels/val" / f"{stem}.txt").write_text("\n".join(lines) + "\n")
    manifest.append({"file_name": f"{stem}.png", "combo": combo_of(stem), "label_zip": lzn, "image_zip": izn,
                     "category_ids": " ".join(str(c) for c, _ in pills)})

json.dump({"images": coco_images, "annotations": coco_anns, "categories": cats},
          open(HOLD / "holdout_annotations.json", "w"), ensure_ascii=False)
with open(HOLD / "manifest.csv", "w", newline="", encoding="utf-8-sig") as f:
    w = csv.DictWriter(f, fieldnames=list(manifest[0])); w.writeheader(); w.writerows(manifest)
yaml = []
for l in (BASE / "data.yaml").read_text().splitlines():
    if l.startswith("path:"):    l = f'path: "{HY}"'
    elif l.startswith("train:"): l = "train: images/val"      # 평가 전용 (형식상 필요)
    yaml.append(l)
(HY / "data.yaml").write_text("\n".join(yaml) + "\n")

print(f"홀드아웃: {len(chosen)}장 / 조합 {len({combo_of(c[0]) for c in chosen})}개 / 박스 {len(coco_anns)}개 / 클래스 {len(cls_cnt)}개")
print("박스 적은 클래스 5개:", sorted(cls_cnt.items(), key=lambda x: x[1])[:5])


# ### 0-B. 홀드아웃으로 0.74832 모델 평가
#
# **결과:** mAP50 0.988 / mAP75 0.987 / **mAP50-95 0.984** / AP@0.95 0.962. 가장 낮은 클래스 신바로 0.849, 울트라셋 0.877. 혼동 쌍 없음.
#
# **결론:** 처음 보는 조합도 0.98 → **과적합 아님.** 위치·종류 구분 모두 정상.

# In[30]:


# ── 진단 B: 홀드아웃으로 현재 모델(0.74832) 평가 → IoU별 / 클래스별 / 혼동 ──
import numpy as np
from ultralytics import YOLO

WEIGHTS = ROOT / "data/runs/june_overnight_aihub_masked_s/weights/last.pt"
model = YOLO(str(WEIGHTS))
r = model.val(data=str(HY / "data.yaml"), split="val", imgsz=960, batch=8, conf=0.001, iou=0.7,
              max_det=100, device="mps", project=str(ROOT / "data/runs"), name="diag_holdout_eval",
              plots=True, verbose=False)

print("\n[1] IoU 기준별 AP (낮은 IoU는 높은데 높은 IoU에서 급락하면 → 박스 위치 정확도 문제)")
for t, v in zip(np.arange(0.5, 1.0, 0.05), r.box.all_ap.mean(0)):
    print(f"   IoU {t:.2f}: {v:.3f}")
print(f"   mAP50 {r.box.map50:.4f} / mAP75 {r.box.map75:.4f} / mAP50-95 {r.box.map:.4f}")

print("\n[2] 점수 낮은 클래스 10개 (AP50 낮음 → 분류 문제, AP50 높고 AP50-95 낮음 → 위치 문제)")
names = model.names
for c, a50, a in sorted(zip(r.box.ap_class_index, r.box.ap50, r.box.ap), key=lambda x: x[2])[:10]:
    print(f"   {names[c]:28s} AP50 {a50:.3f}  AP50-95 {a:.3f}")

print("\n[3] 자주 헷갈리는 쌍 (정답 → 예측), 놓친 박스 많은 클래스")
cm = r.confusion_matrix.matrix; nc = len(names)           # 행 = 예측, 열 = 정답, 마지막 = 배경
pairs = sorted([(cm[p, t], t, p) for p in range(nc) for t in range(nc) if p != t and cm[p, t] > 0], reverse=True)[:10]
for n, t, p in pairs:
    print(f"   {names[t]} → {names[p]} : {int(n)}회")
fn = sorted([(cm[nc, t], t) for t in range(nc) if cm[nc, t] > 0], reverse=True)[:5]
print("   놓침:", [(names[t], int(n)) for n, t in fn])


# ### 0-C. 박스 여백 비교 (박스 경계 ↔ 실제 알약 경계, px)
#
# **결과:** 여백 중앙값 대회 좌10 상8.5 우10 하7 / AI Hub 좌9 상10 우9 하10.
#
# **결론:** 중앙값은 비슷 → 이 방법으로는 차이 안 보임. (일부 박스만 크게 어긋나는 건 5·6번에서 발견)

# In[31]:


# ── 진단 C: 박스 여백 비교 — 박스 경계와 실제 알약 경계 사이 거리(px), +면 박스가 알약보다 큼 ──
def margins(img, box, pad=30, thr=30):
    x, y, w, h = map(int, box); H, W = img.shape[:2]
    x0, y0, x1, y1 = max(0, x - pad), max(0, y - pad), min(W, x + w + pad), min(H, y + h + pad)
    crop = img[y0:y1, x0:x1].astype(np.float32)
    ring = np.concatenate([crop[:5].reshape(-1, 3), crop[-5:].reshape(-1, 3), crop[:, :5].reshape(-1, 3), crop[:, -5:].reshape(-1, 3)])
    m = (np.linalg.norm(crop - np.median(ring, 0), axis=2) > thr).astype(np.uint8)   # 배경색과 다른 픽셀 = 알약
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    n, _, st, _ = cv2.connectedComponentsWithStats(m)
    if n < 2: return None
    tx, ty, tw, th = st[1 + np.argmax(st[1:, cv2.CC_STAT_AREA]), :4]
    tx += x0; ty += y0
    return (tx - x, ty - y, (x + w) - (tx + tw), (y + h) - (ty + th))   # 좌, 상, 우, 하

random.seed(0)
comp = []                                                  # 대회 224장 박스
for s in ["train", "val"]:
    for p in (BASE / "labels" / s).glob("*.txt"):
        imgp = next((BASE / "images" / s).glob(p.stem + ".*"))
        for l in p.read_text().split("\n"):
            if l.strip():
                _, cx, cy, bw, bh = map(float, l.split()); comp.append((imgp, (cx, cy, bw, bh), "yolo"))
ex = json.load(open(EXTRA / "extra_annotations.json")); fn_of = {im["id"]: im["file_name"] for im in ex["images"]}
aih = [(EXTRA / "train_images" / fn_of[a["image_id"]], a["bbox"], "coco") for a in ex["annotations"]]

def measure(items, k=300):
    out, cache = [], {}
    for imgp, b, kind in random.sample(items, min(k, len(items))):
        if imgp not in cache: cache = {imgp: np.asarray(Image.open(imgp).convert("RGB"))}
        img = cache[imgp]; H, W = img.shape[:2]
        if kind == "yolo":
            cx, cy, bw, bh = b; b = ((cx - bw / 2) * W, (cy - bh / 2) * H, bw * W, bh * H)
        mg = margins(img, b)
        if mg: out.append(mg)
    return np.array(out)

mc, ma = measure(comp), measure(aih)
for name, arr in [("대회", mc), ("AI Hub", ma)]:
    med = np.median(arr, 0)
    print(f"{name:7s} 측정 {len(arr)}개 | 여백 중앙값(px) 좌 {med[0]:.1f} 상 {med[1]:.1f} 우 {med[2]:.1f} 하 {med[3]:.1f} | 평균 {arr.mean():.1f}")


# ### 0-D. 진단 D 첫 버전 (대체됨 → 3번)
#
# 라벨 누락 예시 출력이 없는 이전 버전. 결과는 3번과 같음.

# In[32]:


# ── 진단 D: 대회 이미지에 "56종 외 알약" 또는 "라벨 없는 우리 알약"이 있는지 + 테스트 예측 분포 ──
import json, re, csv
from pathlib import Path
from collections import defaultdict, Counter

ROOT = Path("..").resolve()
OURS = set(json.load(open(ROOT / "data/processed/team_baseline_yolo/class_map.json")).values())

lab = defaultdict(set)                                    # 이미지 stem → 라벨 있는 알약 코드
for p in (ROOT / "data/raw/train_annotations").rglob("*.json"):
    if re.fullmatch(r"K-\d{6}", p.parent.name):
        lab[p.stem].add(int(p.parent.name[2:]))

stats, examples = Counter(), []
for img in sorted((ROOT / "data/raw/train_images").glob("*")):
    codes = {int(c) for c in img.stem.split("_")[0].split("-")[1:]}   # 파일 이름의 조합 = 사진 속 알약
    foreign, missing = codes - OURS, (codes & OURS) - lab[img.stem]
    stats[f"알약 {len(codes)}개 조합"] += 1
    if foreign: stats["56종 외 알약 포함"] += 1
    if missing: stats["우리 알약인데 라벨 없음"] += 1
    if foreign and len(examples) < 5: examples.append((img.name, len(codes), len(foreign)))
print(f"대회 학습 이미지 {len(list((ROOT / 'data/raw/train_images').glob('*')))}장:", dict(stats))
print("56종 외 알약 포함 예시 (파일, 알약 수, 56종 외 수):", examples)

rows = list(csv.DictReader(open(ROOT / "data/submissions/june_overnight_aihub_masked_s_maxdet100.csv")))
hi = Counter(r["image_id"] for r in rows if float(r["score"]) >= 0.5)
print("\n테스트: 점수 0.5 이상 박스 수별 이미지 수:", dict(sorted(Counter(hi.values()).items())),
      "/ 0개:", 842 - len(hi))


# ## 1. test와 비슷한 AI Hub 사진 찾기 (pHash)
#
# 사진 지문(pHash)으로 test 842장과 AI Hub 5,968장을 비교.
#
# **결과:** 거리 ≤10 쌍 22,585개 (test 760장). 거리 0(완전히 같은 장면)은 AI Hub가 알약 하나만 바꿔 촬영해서 생김. 비교 그림 저장: `data/runs/diag_similar/similar_pairs.png`

# In[34]:


# ── test와 비슷한 AI Hub 학습 사진 찾기 (pHash) + 비교 그림 저장 ──
import numpy as np, cv2
from pathlib import Path
from PIL import Image, ImageDraw

ROOT = Path("..").resolve()
OUT  = ROOT / "data/runs/diag_similar"; OUT.mkdir(parents=True, exist_ok=True)
TH, N_SHOW = 10, 6                                        # 거리 기준 (팀원 #25와 동일) / 보여줄 쌍 수

def phash(p):                                             # 32x32 흑백 → DCT → 왼쪽 위 8x8의 중앙값 비교 = 64비트
    g = cv2.resize(np.asarray(Image.open(p).convert("L")), (32, 32), interpolation=cv2.INTER_AREA).astype(np.float32)
    d = cv2.dct(g)[:8, :8].flatten()
    return d > np.median(d)

test = sorted((ROOT / "data/raw/test_images").glob("*.png"))
aih  = sorted((ROOT / "data/external/aihub/extra/train_images").glob("*.png")) + \
       sorted((ROOT / "data/external/aihub/extra_masked/train_images").glob("*.png"))
print(f"해시 계산: test {len(test)}장, AI Hub 학습 {len(aih)}장 (몇 분 걸림)")
T = np.array([phash(p) for p in test], np.float32)
A = np.array([phash(p) for p in aih], np.float32)

D = 64 - (T @ A.T + (1 - T) @ (1 - A).T)                 # 해밍 거리 (다른 비트 수)
ti, ai = np.where(D <= TH)
print(f"거리 ≤{TH} 쌍: {len(ti)}개 / 관련 test {len(set(ti))}장 / 관련 AI Hub 학습 사진 {len(set(ai))}장")

order = np.argsort(D[ti, ai])[:N_SHOW]                    # 가장 비슷한 쌍부터
W, H = 300, 393                                           # 976x1280 비율 유지 축소
canvas = Image.new("RGB", (W * 2 + 10, (H + 30) * len(order)), "white")
dr = ImageDraw.Draw(canvas)
for k, j in enumerate(order):
    t, a = test[ti[j]], aih[ai[j]]
    y = k * (H + 30)
    canvas.paste(Image.open(t).convert("RGB").resize((W, H)), (0, y + 30))
    canvas.paste(Image.open(a).convert("RGB").resize((W, H)), (W + 10, y + 30))
    dr.text((5, y + 8), f"TEST {t.name}   |   AIHUB {a.name[:40]}   dist={int(D[ti[j], ai[j]])}", fill="black")
    print(f"  dist {int(D[ti[j], ai[j]]):2d}: test {t.name}  ↔  {a.name}")
canvas.save(OUT / "similar_pairs.png")
print("저장:", OUT / "similar_pairs.png")


# ## 2. 진단 E: 같은 장면 test 33장에서 예측 vs AI Hub 라벨
#
# **결과:** 라벨 박스 69개 중 같은 클래스로 맞힘 82.6%, 못 찾음 14.5%, 클래스 틀림 2.9%. 맞힌 박스 IoU 평균 0.951.
#
# **결론:** 같은 장면 33장(4%)뿐이고 점수도 0.75라 **누수로 점수가 부풀었다고 보기 어려움**.

# In[36]:


# ── 진단 E: 거리 0 쌍둥이에서 "우리 예측"과 "쌍둥이 학습 사진의 라벨"을 비교 ──
import json, csv
import numpy as np
from collections import defaultdict, Counter

assert "D" in globals(), "위의 pHash 셀을 먼저 실행해야 함"
ROOT = Path("..").resolve()

gt = {}                                                    # 학습 사진 파일명 → [(K-코드, x, y, w, h)]
for folder, fname in [("extra", "extra_annotations.json"), ("extra_masked", "extra_masked_annotations.json")]:
    coco = json.load(open(ROOT / "data/external/aihub" / folder / fname))
    fn = {im["id"]: im["file_name"] for im in coco["images"]}
    for a in coco["annotations"]:
        gt.setdefault(fn[a["image_id"]], []).append((a["category_id"], *a["bbox"]))

pred = defaultdict(list)                                   # 테스트 image_id → [(K-코드, x, y, w, h, score)]
for r in csv.DictReader(open(ROOT / "data/submissions/june_overnight_aihub_masked_s_maxdet100.csv")):
    pred[int(r["image_id"])].append((int(r["category_id"]), *map(float, (r["bbox_x"], r["bbox_y"], r["bbox_w"], r["bbox_h"], r["score"]))))

def iou(a, b):
    ax2, ay2, bx2, by2 = a[0] + a[2], a[1] + a[3], b[0] + b[2], b[1] + b[3]
    iw, ih = max(0, min(ax2, bx2) - max(a[0], b[0])), max(0, min(ay2, by2) - max(a[1], b[1]))
    inter = iw * ih
    return inter / (a[2] * a[3] + b[2] * b[3] - inter + 1e-9)

ti0, ai0 = np.where(D == 0)                                # 지문 완전 일치 쌍만
twin = {}
for t, a in zip(ti0, ai0):
    twin.setdefault(t, a)                                  # 테스트 1장당 쌍둥이 1장
print(f"거리 0 쌍둥이가 있는 테스트: {len(twin)}장")

res, ious, extra_cls, extra_n = Counter(), [], Counter(), Counter()
for t, a in twin.items():
    tid, boxes = int(test[t].stem), gt.get(aih[a].name, [])
    P = pred[tid]
    used = set()
    for cid, *g in boxes:                                  # 쌍둥이 라벨 박스마다 예측과 대조
        best = max(((iou(g, p[1:5]), k) for k, p in enumerate(P) if p[0] == cid), default=(0, -1))
        anyc = max((iou(g, p[1:5]) for p in P), default=0)
        if best[0] >= 0.75:
            res["같은 클래스로 맞힘 (IoU≥0.75)"] += 1; ious.append(best[0]); used.add(best[1])
        elif anyc >= 0.75:
            res["위치는 맞는데 클래스 틀림"] += 1
        else:
            res["못 찾음"] += 1
    hi = [p for k, p in enumerate(P) if k not in used and p[5] >= 0.5]   # 쌍둥이 라벨에 없는 높은 점수 예측
    extra_n[len(hi)] += 1
    for p in hi: extra_cls[p[0]] += 1

total = sum(res.values())
print(f"쌍둥이 라벨 박스 {total}개:", {k: f"{v} ({v/total:.1%})" for k, v in res.items()})
print(f"맞힌 박스의 IoU: 평균 {np.mean(ious):.3f} / IoU≥0.95 비율 {np.mean(np.array(ious) >= 0.95):.1%}")
print("쌍둥이 라벨 밖의 높은 점수(≥0.5) 예측 수별 테스트 장수:", dict(sorted(extra_n.items())))
print("그 예측의 클래스 상위 5개:", extra_cls.most_common(5))


# ## 3. 진단 D: 56종 외 알약 / 라벨 없는 우리 알약 / test 예측 분포
#
# **결과:** 대회 학습 232장 중 56종 외 알약 0장, 라벨 누락 8장. test는 점수 0.5 이상 4개 박스인 사진이 541장.
#
# **결론:** 56종 외 알약은 원인 아님. 라벨 누락은 영향 작음.

# In[37]:


# ── 진단 D: 대회 이미지에 "56종 외 알약" 또는 "라벨 없는 우리 알약"이 있는지 + 테스트 예측 분포 ──
import json, re, csv
from pathlib import Path
from collections import defaultdict, Counter

ROOT = Path("..").resolve()
OURS = set(json.load(open(ROOT / "data/processed/team_baseline_yolo/class_map.json")).values())

lab = defaultdict(set)                                    # 이미지 stem → 라벨 있는 알약 코드
for p in (ROOT / "data/raw/train_annotations").rglob("*.json"):
    if re.fullmatch(r"K-\d{6}", p.parent.name):
        lab[p.stem].add(int(p.parent.name[2:]))

imgs = sorted((ROOT / "data/raw/train_images").glob("*"))
stats, examples = Counter(), []
for img in imgs:
    codes = {int(c) for c in img.stem.split("_")[0].split("-")[1:]}   # 파일 이름의 조합 = 사진 속 알약
    foreign, missing = codes - OURS, (codes & OURS) - lab[img.stem]
    stats[f"알약 {len(codes)}개 조합"] += 1
    if foreign: stats["56종 외 알약 포함"] += 1
    if missing: stats["우리 알약인데 라벨 없음"] += 1
    if (foreign or missing) and len(examples) < 5:
        examples.append((img.name, len(codes), len(foreign), len(missing)))
print(f"대회 학습 이미지 {len(imgs)}장:", dict(stats))
print("예시 (파일, 알약 수, 56종 외 수, 라벨 없는 우리 알약 수):", examples)

rows = list(csv.DictReader(open(ROOT / "data/submissions/june_overnight_aihub_masked_s_maxdet100.csv")))
hi = Counter(r["image_id"] for r in rows if float(r["score"]) >= 0.5)
print("\n테스트: 점수 0.5 이상 박스 수별 이미지 수:", dict(sorted(Counter(hi.values()).items())),
      "/ 0개:", 842 - len(hi))


# ## 4. 진단 F: 중복 예측 / 라벨 누락 알약 종류
#
# **결과:** 같은 자리 겹친 박스 없음. 라벨 누락: 일양하이트린 4, 에어탈·글리아타민·마도파·글리틴 각 1.
#
# **결론:** 중복 예측은 원인 아님.

# In[38]:


# ── 진단 F: 테스트에서 같은 자리에 겹친 높은 점수 박스(중복 예측)가 있는지 + 라벨 누락 8장의 코드 ──
import csv, json
from collections import defaultdict, Counter
from pathlib import Path

ROOT = Path("..").resolve()
names = {c["id"]: c["name"] for c in json.load(open(ROOT / "data/processed/team_baseline/train_annotations.json"))["categories"]}

def iou(a, b):
    ax2, ay2, bx2, by2 = a[0] + a[2], a[1] + a[3], b[0] + b[2], b[1] + b[3]
    iw, ih = max(0, min(ax2, bx2) - max(a[0], b[0])), max(0, min(ay2, by2) - max(a[1], b[1]))
    return iw * ih / (a[2] * a[3] + b[2] * b[3] - iw * ih + 1e-9)

P = defaultdict(list)
for r in csv.DictReader(open(ROOT / "data/submissions/june_overnight_aihub_masked_s_maxdet100.csv")):
    if float(r["score"]) >= 0.5:
        P[r["image_id"]].append((int(r["category_id"]), [float(r[k]) for k in ("bbox_x", "bbox_y", "bbox_w", "bbox_h")], float(r["score"])))

dup_img, pairs = Counter(), Counter()
for iid, bs in P.items():
    d = [(a, b) for i, a in enumerate(bs) for b in bs[i + 1:] if iou(a[1], b[1]) >= 0.5]
    dup_img[len(bs)] += bool(d)
    for a, b in d:
        pairs[tuple(sorted((names[a[0]], names[b[0]])))] += 1
n_by = Counter(len(bs) for bs in P.values())
print("점수 0.5 이상 박스 수별: 겹친 박스가 있는 이미지 / 전체")
for k in sorted(n_by): print(f"   {k}개: {dup_img[k]} / {n_by[k]}")
print("겹친 클래스 쌍 상위 10:")
for (a, b), n in pairs.most_common(10): print(f"   {a} ↔ {b}: {n}")

import re
lab = defaultdict(set)
for p in (ROOT / "data/raw/train_annotations").rglob("*.json"):
    if re.fullmatch(r"K-\d{6}", p.parent.name): lab[p.stem].add(int(p.parent.name[2:]))
miss = Counter()
for img in (ROOT / "data/raw/train_images").glob("*"):
    codes = {int(c) for c in img.stem.split("_")[0].split("-")[1:]}
    for c in codes - lab[img.stem]: miss[c] += 1
print("\n대회 학습 이미지에서 라벨이 빠진 알약:", [(names.get(c, c), n) for c, n in miss.most_common()])


# ## 5. 진단 G: 대회 학습 사진 ↔ 같은 장면 AI Hub 사진의 박스 비교
#
# **결과:** 72쌍, 같은 알약 박스 129개. IoU 평균 0.940 / 중앙값 0.986. IoU ≥0.95 79.8%.
#
# **결론:** 일부(15~20%) 박스가 어긋남 → 원인은 6번에서 확인.

# In[39]:


# ── 진단 G: 대회 학습 사진 ↔ 거리 0 AI Hub 쌍둥이에서, 같은 알약의 "대회 박스 vs AI Hub 박스" IoU ──
import json, re, numpy as np
from collections import defaultdict
from pathlib import Path

assert all(v in globals() for v in ["phash", "A", "aih", "gt", "iou"]), "pHash 셀과 진단 E 셀을 먼저 실행"
ROOT = Path("..").resolve()

comp_imgs = sorted((ROOT / "data/raw/train_images").glob("*.png"))
C = np.array([phash(p) for p in comp_imgs], np.float32)
DC = 64 - (C @ A.T + (1 - C) @ (1 - A).T)

comp_box = defaultdict(list)                               # 대회 사진 stem → [(K-코드, x, y, w, h)]
for p in (ROOT / "data/raw/train_annotations").rglob("*.json"):
    if re.fullmatch(r"K-\d{6}", p.parent.name):
        d = json.load(open(p))
        for a in d["annotations"]:
            if len(a["bbox"]) == 4:
                comp_box[p.stem].append((int(p.parent.name[2:]), *a["bbox"]))

ious, n_pair = [], 0
for ci, ai in zip(*np.where(DC == 0)):
    n_pair += 1
    for cid, *g in comp_box[comp_imgs[ci].stem]:
        for cid2, *h in gt.get(aih[ai].name, []):
            if cid == cid2:
                ious.append(iou(g, h))
ious = np.array(ious)
print(f"거리 0 쌍: {n_pair}개 / 같은 알약 박스 비교: {len(ious)}개")
if len(ious):
    print(f"대회 박스 vs AI Hub 박스 IoU: 평균 {ious.mean():.3f} / 중앙값 {np.median(ious):.3f}")
    for t in [0.75, 0.85, 0.90, 0.95]:
        print(f"   IoU ≥ {t:.2f}: {np.mean(ious >= t):.1%}")


# ## 6. 진단 H: 어긋난 박스 그려보기 (초록 = 대회, 빨강 = AI Hub)
#
# **결과:** IoU < 0.95 박스 26줄 (같은 박스 중복 포함, 실제 문제는 10여 개). 폭차·높이차 부호가 섞임.
#
# **결론:** 박스 그리는 **기준 차이가 아님**. 섞여 있는 것:
# - AI Hub 라벨 오류: K-019232(옆으로 밀림), K-041768(캡슐 절반만)
# - 대회 라벨 오류: `K-003351-019232-029667_0_2_1_2_70_000_200.png`의 K-019232 (위쪽 60%만)
# - 라벨은 맞고 알약 위치만 다름: K-032310 등
#
# 그림: `data/runs/diag_box_mismatch/mismatch_pairs.png`

# In[41]:


# ── 진단 H: 어긋난 박스 쌍 그려보기 (대회 박스 vs AI Hub 박스, IoU < 0.95) ──
import cv2, numpy as np, matplotlib.pyplot as plt
from pathlib import Path

assert all(v in globals() for v in ["comp_imgs", "DC", "comp_box", "aih", "gt", "iou"]), "진단 G 셀을 먼저 실행"
OUT = Path("..").resolve() / "data/runs/diag_box_mismatch"
OUT.mkdir(parents=True, exist_ok=True)

# 1) 어긋난 쌍 모으기: (IoU, 대회 사진 경로, AI Hub 사진 경로, K-코드, 대회 박스, AI Hub 박스)
bad = []
for ci, ai in zip(*np.where(DC == 0)):
    for cid, *g in comp_box[comp_imgs[ci].stem]:
        for cid2, *h in gt.get(aih[ai].name, []):
            if cid == cid2:
                v = iou(g, h)
                if v < 0.95:
                    bad.append((v, comp_imgs[ci], aih[ai], cid, g, h))
bad.sort(key=lambda x: x[0])                                # 가장 많이 어긋난 것부터
print(f"IoU < 0.95 박스: {len(bad)}개")

# 2) 박스 주변만 잘라서 그리기 (초록 = 대회 박스, 빨강 = AI Hub 박스)
def crop_draw(img_path, g, h, pad=60):
    img = cv2.cvtColor(cv2.imread(str(img_path)), cv2.COLOR_BGR2RGB)
    gx, gy, gw, gh = map(int, g)
    hx, hy, hw, hh = map(int, h)
    cv2.rectangle(img, (gx, gy), (gx + gw, gy + gh), (0, 200, 0), 3)    # 대회 박스
    cv2.rectangle(img, (hx, hy), (hx + hw, hy + hh), (230, 0, 0), 3)    # AI Hub 박스
    x0 = max(0, min(gx, hx) - pad)                                       # 두 박스를 감싸는 영역 + 여백
    y0 = max(0, min(gy, hy) - pad)
    x1 = min(img.shape[1], max(gx + gw, hx + hw) + pad)
    y1 = min(img.shape[0], max(gy + gh, hy + hh) + pad)
    return img[y0:y1, x0:x1]

N = min(12, len(bad))                                       # 최대 12쌍
fig, axes = plt.subplots(N, 2, figsize=(8, 4 * N))
axes = np.atleast_2d(axes)
for r, (v, cp, ap, cid, g, h) in enumerate(bad[:N]):
    axes[r, 0].imshow(crop_draw(cp, g, h))
    axes[r, 0].set_title(f"대회 사진 | K-{cid:06d} | IoU {v:.3f}", fontsize=9)
    axes[r, 1].imshow(crop_draw(ap, g, h))
    axes[r, 1].set_title(f"AI Hub 사진 | 대회 w,h={g[2]:.0f},{g[3]:.0f} / AIHub w,h={h[2]:.0f},{h[3]:.0f}", fontsize=9)
    for a in axes[r]:
        a.axis("off")
plt.tight_layout()
plt.savefig(OUT / "mismatch_pairs.png", dpi=90)
plt.show()

# 3) 어긋난 방향 요약: AI Hub 박스가 더 큰지 작은지, 중심이 얼마나 밀렸는지
for v, cp, ap, cid, g, h in bad:
    dw, dh = h[2] - g[2], h[3] - g[3]                                    # +면 AI Hub 박스가 더 큼
    dcx = (h[0] + h[2] / 2) - (g[0] + g[2] / 2)                          # 중심 x 이동
    dcy = (h[1] + h[3] / 2) - (g[1] + g[3] / 2)                          # 중심 y 이동
    print(f"IoU {v:.3f} | K-{cid:06d} | 폭차 {dw:+5.0f} 높이차 {dh:+5.0f} | 중심이동 ({dcx:+5.0f}, {dcy:+5.0f}) | {cp.name}")
