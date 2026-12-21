#!/usr/bin/env python
# coding: utf-8

# # 02 · AI Hub 데이터 추가 (데이터셋 576 · 경구약제조합 5000종)
#
# **원본:** `data_validation.ipynb` 셀 0~12 (셀 13~16 진단은 `03_diagnosis.ipynb`) (출력 그대로 복사)
#
# ## 이 파일에 있는 것
# | 섹션 | 내용 | 결론 | 분류 |
# |---|---|---|---|
# | 1. 다운로드 정리 | 받을 zip 결정, 조각 합치기 | TL/TS 1·3~8, VL/VS 1 (**TL_2/TS_2 금지**) | 한 번만 |
# | 2. 1단계 추출 | 56종만 있는 사진 | `extra/` **316장** | **필수** |
# | 3. (안 씀) 224+316 데이터 | 590장 | 학습 안 함 → 4로 대체 | 기록용 |
# | 4. 가리기 미리보기 | 56종 외 알약 지우기 시험 | v1 단색 → **v2 inpainting 채택** | 확인용 |
# | 5. 밤샘 파이프라인 | 가리기 + 학습 + CSV | `extra_masked/` **5,652장** → **Kaggle 0.74832** | **필수** |
# | 6. 제출 CSV | max_det 4 / max_det 100 | 둘 다 **0.74832** → max_det 늘려도 효과 없음 | 기록용 |
#
# ## 최종 결론
# - 대회 224장 + AI Hub 316장 + 가린 사진 5,652장 = 6,188장으로 11s · 960 · 30에포크 학습 → **0.68211 → 0.74832**.
# - 팀 공유 시 **필수 셀은 2(셀 4)와 5(셀 10)**. AI Hub는 재배포 금지라 데이터 대신 코드를 공유.
# - `extra/`에 박스 이상 4장이 남아 있음 (학습 때는 제외됨) → 공유 전 정리 필요.
# - 다음 단계 → `03_diagnosis.ipynb`

# ## 1. 다운로드 정리 (한 번만 실행)

# ### 1-1. 라벨 zip 검사 → 받을 이미지 zip 결정
#
# **결론:** TS 1, 3~8, VS 1을 받음. TL_2/TS_2는 금지라 제외.

# In[7]:


# ── AI Hub 조합 라벨 zip 검사: 어떤 이미지 zip(TS)을 받을지 결정 ──
import re, json, zipfile
from pathlib import Path
from collections import Counter

ROOT = Path("..").resolve()
DL   = ROOT / "data/external/aihub/download"               # aihubshell 다운로드 폴더 (하위 폴더까지 검색)
TEAM = ROOT / "data/processed/team_baseline"
BANNED = {"TL_2_조합.zip", "TS_2_조합.zip"}                 # 대회 규칙상 금지

# 우리 56개 클래스와 현재 박스 수
cats, ours_cnt = {}, Counter()
for f in ["train", "validation"]:
    d = json.load(open(TEAM / f"{f}_annotations.json"))
    cats.update({c["id"]: c["name"] for c in d["categories"]})
    ours_cnt.update(a["category_id"] for a in d["annotations"])
OURS = set(cats)
our_files = {p.stem for p in (ROOT / "data/raw/train_images").iterdir()}   # 우리 학습 사진 이름 (중복 검사용)

zips = sorted(DL.rglob("*_조합.zip"))
print(f"찾은 zip {len(zips)}개")
for zp in zips:
    print(f"  {zp.name:16s} {zp.stat().st_size / 1e6:6.2f} MB")

combo_re = re.compile(r"(K-\d{6}(?:-\d{6})+)_[^/]*\.json$")   # 라벨 파일 이름에서 약 조합 추출
summary, gain_total = {}, Counter()
for zp in zips:
    assert zp.name not in BANNED, f"금지된 파일이 섞여 있음: {zp.name}"
    images = {}                                               # 이미지 이름 → 약 코드 집합
    with zipfile.ZipFile(zp) as z:
        for n in z.namelist():
            m = combo_re.search(n)
            if m:
                images[Path(n).stem] = {int(c) for c in m.group(1)[2:].split("-")}
    all_ours = [s for s, c in images.items() if c <= OURS]     # 사진 속 약이 전부 우리 클래스
    any_ours = [s for s, c in images.items() if c & OURS]      # 우리 클래스가 하나라도 있음
    gain = Counter(k for s in all_ours for k in images[s])     # 추가되는 박스 수 (전부 우리 클래스인 사진 기준)
    gain_total.update(gain)
    overlap = len(set(images) & our_files)                     # 우리 학습 사진과 같은 이름 (0이어야 정상)
    summary[zp.name] = (len(images), len(all_ours), len(any_ours), overlap)

print(f"\n{'zip':16s} {'전체 이미지':>10s} {'전부 우리 클래스':>14s} {'일부 포함':>8s} {'우리와 중복':>10s}")
for k, (a, b, c, o) in summary.items():
    print(f"{k:16s} {a:10d} {b:14d} {c:8d} {o:10d}")

print(f"\n{'클래스':36s} {'현재':>5s} {'추가 가능':>8s}")
for cid in sorted(OURS, key=lambda c: ours_cnt[c]):            # 희소한 클래스부터
    print(f"{cats[cid]:36s} {ours_cnt[cid]:5d} {gain_total[cid]:8d}")


# ### 1-2. 라벨 zip 조각 합치기
#
# **결과:** TL 8개 zip 정상.

# In[6]:


# ── 남아 있는 .zip.partN 조각을 직접 합쳐서 0바이트 zip을 덮어씀 ──
import re, zipfile
from pathlib import Path
from collections import defaultdict

DL = Path("..").resolve() / "data/external/aihub/download"
groups = defaultdict(list)                                    # zip 경로 → 조각 목록
for p in DL.rglob("*.zip.part*"):
    groups[p.with_name(p.name.split(".part")[0])].append(p)

for out, parts in groups.items():
    assert out.name not in {"TL_2_조합.zip", "TS_2_조합.zip"}, f"금지 파일: {out.name}"
    parts.sort(key=lambda p: int(re.search(r"\.part(\d+)$", p.name).group(1)))   # part 번호 순서
    with open(out, "wb") as f:
        for p in parts:
            f.write(p.read_bytes())
    ok = zipfile.is_zipfile(out)                               # 정상 zip인지 확인
    print(f"{out.name:16s} 조각 {len(parts)}개 → {out.stat().st_size / 1e6:6.2f} MB, zip 정상: {ok}")


# ### 1-3. 이미지 zip 조각 이어 붙이기
#
# 조각 이름이 바이트 위치(`part1073741824` …)라 숫자 순서대로 붙임.
#
# **결과:** TS zip 3.6~3.7GB, 모두 정상.

# In[8]:


# ── 남은 조각을 기존 zip(= part0) 뒤에 숫자 순서대로 이어 붙이기 ──
import re, zipfile
from pathlib import Path
from collections import defaultdict

DL = Path("..").resolve() / "data/external/aihub/download"
groups = defaultdict(list)                                       # zip 경로 → 남은 조각
for p in DL.rglob("*.zip.part*"):
    groups[p.with_name(p.name.split(".part")[0])].append(p)

for out, parts in groups.items():
    assert out.name not in {"TL_2_조합.zip", "TS_2_조합.zip"}, f"금지 파일: {out.name}"
    nums = [int(re.search(r"\.part(\d+)$", p.name).group(1)) for p in parts]
    assert 0 not in nums, f"part0가 남아 있음 → 처음부터 병합해야 함: {out.name}"
    assert out.exists() and out.stat().st_size > 0, f"앞부분(zip)이 없음: {out.name}"
    parts = [p for _, p in sorted(zip(nums, parts))]             # 숫자 순서 정렬
    with open(out, "ab") as f:                                   # 기존 zip 뒤에 이어 쓰기
        for p in parts:
            f.write(p.read_bytes())
    ok = zipfile.is_zipfile(out)
    print(f"{out.name:16s} 조각 {len(parts)}개 추가 → {out.stat().st_size / 1e9:.2f} GB, zip 정상: {ok}")
    if ok:
        for p in parts:
            p.unlink()                                           # 정상일 때만 조각 삭제


# ### 1-4. zip 내부 구조 확인 (확인용)
#
# 조합 폴더마다 각도 3장(70/75/90).

# In[9]:


# ── 이미지 zip 내부 경로 구조 확인 ──
for name in ["TS_6_조합.zip", "VS_1_조합.zip"]:
    z = zipfile.ZipFile(next(DL.rglob(name)))
    names = z.namelist()
    print(name, "항목 수:", len(names))
    print("\n".join(names[:5]), "\n")


# ## 2. 1단계 추출: 56종만 있는 사진 ⭐ 필수
#
# 라벨 zip과 이미지 zip 번호가 짝이 안 맞아 **전체 이미지 색인**으로 찾음. K-코드는 JSON 부모 폴더 이름에서 가져옴 (`category_id`는 항상 1).
#
# **결과:** `data/external/aihub/extra/` **316장**. 제외: 다른 알약 포함 11,679 / 라벨 누락 20 / 이미지 없음 6 / `._` 파일·오류 폴더 무시.

# In[14]:


# ── AI Hub 조합 데이터 중 "알약이 모두 우리 클래스"인 이미지만 추출 (모델 무관 형식) ──
import json, zipfile, csv, re
from pathlib import Path
from collections import defaultdict, Counter

ROOT = Path("..").resolve()
DL   = ROOT / "data/external/aihub/download"
OUT  = ROOT / "data/external/aihub/extra"
BANNED = {"TL_2_조합.zip", "TS_2_조합.zip"}
assert not OUT.exists(), f"이미 있음 → 지우고 다시 실행: {OUT}"

cats = json.load(open(ROOT / "data/processed/team_baseline/train_annotations.json"))["categories"]
OURS = {c["id"] for c in cats}                                    # 우리 56개 클래스 id
NAME = {c["id"]: c["name"] for c in cats}
raw_stems = {p.stem for p in (ROOT / "data/raw/train_images").glob("*")}   # 대회 원본과 중복 방지

# 이미지 zip 8개 전체를 파일 이름(stem)으로 색인 → 라벨/이미지 zip 번호가 달라도 찾을 수 있게
img_index, izips = {}, {}
for iz in sorted(DL.rglob("[TV]S_*_조합.zip")):
    assert iz.name not in BANNED, f"금지 파일: {iz.name}"
    izips[iz.name] = zipfile.ZipFile(iz)
    for m in izips[iz.name].namelist():
        if m.endswith(".png") and not m.endswith("_index.png"):
            img_index[Path(m).stem] = (iz.name, m)
print("색인된 이미지 수:", len(img_index))

(OUT / "train_images").mkdir(parents=True)
coco_images, coco_anns, manifest = [], [], []
drop, gain, seen = Counter(), Counter(), set()

for lz in sorted(DL.rglob("[TV]L_*_조합.zip")):
    assert lz.name not in BANNED, f"금지 파일: {lz.name}"
    zl = zipfile.ZipFile(lz)

    by_stem = defaultdict(list)                                   # 이미지 stem → 알약별 json 경로들
    for n in zl.namelist():
        if not n.endswith(".json"):
            continue
        parts = Path(n).parts
        if parts[-1].startswith("._") or "__MACOSX" in parts:     # 맥 숨김 메타파일 무시
            drop["맥 메타파일(무시)"] += 1; continue
        if not re.fullmatch(r"K-\d{6}", parts[-2]):               # "K-016551-오류" 같은 비정상 폴더 제외
            drop["오류 표시 라벨(무시)"] += 1; continue
        by_stem[Path(n).stem].append(n)

    kept = 0
    for stem, jnames in sorted(by_stem.items()):
        combo = stem.split("_")[0]                                # K-010487-023319-...
        codes = {int(c) for c in combo.split("-")[1:]}            # 조합에 들어 있는 알약 id
        if not codes or not codes <= OURS:
            drop["우리 클래스 아닌 알약 포함"] += 1; continue

        try:
            docs = [json.loads(zl.read(n)) for n in jnames]
        except json.JSONDecodeError:
            drop["json 깨짐"] += 1; continue
        for n, d in zip(jnames, docs):                            # category_id(=1)를 폴더의 K-코드로 교체
            cid = int(Path(n).parts[-2][2:])
            for a in d["annotations"]:
                a["category_id"] = cid
        anns = [a for d in docs for a in d["annotations"]]
        if {a["category_id"] for a in anns} != codes:
            drop["라벨 누락 알약 있음"] += 1; continue
        if any(len(a["bbox"]) != 4 or a["bbox"][2] <= 0 or a["bbox"][3] <= 0 for a in anns):
            drop["박스 좌표 이상"] += 1; continue
        if stem not in img_index:
            drop["이미지 없음"] += 1; continue
        if stem in raw_stems or stem in seen:
            drop["대회 원본/중복"] += 1; continue
        seen.add(stem)

        iz_name, member = img_index[stem]
        (OUT / "train_images" / f"{stem}.png").write_bytes(izips[iz_name].read(member))   # 이미지 저장
        for n, d in zip(jnames, docs):                                                   # 수정한 json 저장 (원본 구조 유지)
            dst = OUT / "train_annotations" / Path(*Path(n).parts[-3:])
            dst.parent.mkdir(parents=True, exist_ok=True)
            dst.write_text(json.dumps(d, ensure_ascii=False, indent=2), encoding="utf-8")

        info = docs[0]["images"][0]
        img_id = len(coco_images) + 1                              # 새 id (대회 id와 별개)
        coco_images.append({"id": img_id, "file_name": f"{stem}.png",
                            "width": info["width"], "height": info["height"]})
        for a in anns:
            x, y, w, h = a["bbox"]
            coco_anns.append({"id": len(coco_anns) + 1, "image_id": img_id,
                              "category_id": a["category_id"], "bbox": [x, y, w, h],
                              "area": w * h, "iscrowd": 0})
            gain[a["category_id"]] += 1
        manifest.append({"file_name": f"{stem}.png", "label_zip": lz.name, "image_zip": iz_name,
                         "category_ids": " ".join(map(str, sorted(codes))), "n_boxes": len(anns)})
        kept += 1
    print(f"{lz.name:14s} → {kept}장")

print("제외 사유:", dict(drop))
assert manifest, "추출 0장 → 위 제외 사유를 붙여 주세요"

json.dump({"images": coco_images, "annotations": coco_anns, "categories": cats},
          open(OUT / "extra_annotations.json", "w"), ensure_ascii=False)
with open(OUT / "manifest.csv", "w", newline="", encoding="utf-8-sig") as f:
    w = csv.DictWriter(f, fieldnames=list(manifest[0])); w.writeheader(); w.writerows(manifest)

print(f"\n추출: 이미지 {len(coco_images)}장, 박스 {len(coco_anns)}개")
print("\n클래스별 추가 박스:")
for c, n in gain.most_common():
    print(f"  {c:6d} {NAME[c]:20s} +{n}")


# ### 2-1. 박스 미리보기 (확인용)
#
# **결론:** JSON 크기와 실제 크기 일치, 박스 위치 정상.

# In[15]:


# ── AI Hub 추출본 박스 확인: 3장에 박스 + K-코드 그리기 ──
import json, random
from PIL import Image, ImageDraw
from pathlib import Path
from IPython.display import display

EXTRA = Path("..").resolve() / "data/external/aihub/extra"
coco = json.load(open(EXTRA / "extra_annotations.json"))
random.seed(0)
for im in random.sample(coco["images"], 3):
    img = Image.open(EXTRA / "train_images" / im["file_name"]).convert("RGB")
    print(im["file_name"], "/ json 크기:", (im["width"], im["height"]), "/ 실제 크기:", img.size)
    d = ImageDraw.Draw(img)
    for a in coco["annotations"]:
        if a["image_id"] == im["id"]:
            x, y, w, h = a["bbox"]
            d.rectangle([x, y, x + w, y + h], outline="red", width=5)
            d.text((x + 8, y + 8), str(a["category_id"]), fill="red")
    display(img.resize((img.width // 3, img.height // 3)))


# ## 3. (안 씀) 224 + 316장 YOLO 데이터
#
# 590장, 46에포크로 계획했지만 **학습하지 않음** → 가린 사진까지 넣은 5번 파이프라인으로 대체.

# In[16]:


# ── 기존 224장 + AI Hub 316장 → YOLO 형식 + 재샘플링 (새 폴더, 기존 폴더는 읽기만) ──
import json, os, shutil, math
from pathlib import Path
from collections import Counter, defaultdict

ROOT  = Path("..").resolve()
BASE  = ROOT / "data/processed/team_baseline_yolo"
EXTRA = ROOT / "data/external/aihub/extra"
AUG   = ROOT / "data/processed/exp_resample_full_aihub"
assert not AUG.exists(), f"이미 있음: {AUG}"

K2Y = {v: int(k) for k, v in json.load(open(BASE / "class_map.json")).items()}   # K-코드 → YOLO 번호

def link(src, dst):                                                # 하드링크(용량 절약), 안 되면 복사
    try: os.link(src, dst)
    except OSError: shutil.copy2(src, dst)

# (1) 기존 224장: 라벨 그대로
items = []                                                         # (이름, 이미지 경로, 라벨 줄들)
for s in ["train", "val"]:
    for p in sorted((BASE / "labels" / s).glob("*.txt")):
        img = next((BASE / "images" / s).glob(p.stem + ".*"))
        items.append((p.stem, img, p.read_text().strip().splitlines()))
n_comp = len(items)

# (2) AI Hub 316장: COCO 박스 → YOLO (이미지 밖으로 나간 부분은 잘라냄)
coco = json.load(open(EXTRA / "extra_annotations.json"))
anns = defaultdict(list)
for a in coco["annotations"]:
    anns[a["image_id"]].append(a)
for im in coco["images"]:
    W, H = im["width"], im["height"]
    lines = []
    for a in anns[im["id"]]:
        x, y, w, h = a["bbox"]
        x0, y0, x1, y1 = max(0, x), max(0, y), min(W, x + w), min(H, y + h)
        lines.append(f"{K2Y[a['category_id']]} {(x0+x1)/2/W:.6f} {(y0+y1)/2/H:.6f} {(x1-x0)/W:.6f} {(y1-y0)/H:.6f}")
    items.append((Path(im["file_name"]).stem, EXTRA / "train_images" / im["file_name"], lines))

# (3) 재샘플링: 기존과 같은 규칙 (클래스별 '등장 이미지 수' 기준, 최대 3배)
TARGET, MAX_REPEAT = 9, 3
img_count = Counter(c for _, _, ls in items for c in {int(l.split()[0]) for l in ls})
for d in ["images/train", "labels/train", "images/val", "labels/val"]:
    (AUG / d).mkdir(parents=True)
n_aug = 0
for name, img, lines in items:
    cls = {int(l.split()[0]) for l in lines}
    rep = min(MAX_REPEAT, max(math.ceil(TARGET / img_count[c]) for c in cls))
    for i in range(rep):
        nm = name if i == 0 else f"{name}_rs{i}"
        link(img, AUG / "images/train" / f"{nm}{img.suffix}")
        (AUG / "labels/train" / f"{nm}.txt").write_text("\n".join(lines) + "\n")
        n_aug += 1

# (4) val 폴더: 원래 44장 (val=False라 형식상만 필요)
for p in (BASE / "labels/val").glob("*.txt"):
    img = next((BASE / "images/val").glob(p.stem + ".*"))
    link(img, AUG / "images/val" / img.name)
    link(p, AUG / "labels/val" / p.name)

# (5) data.yaml: 팀 것을 복사하고 path만 바꿈 (클래스 순서 동일)
yaml = [f'path: "{AUG}"' if l.startswith("path:") else l for l in (BASE / "data.yaml").read_text().splitlines()]
(AUG / "data.yaml").write_text("\n".join(yaml) + "\n")

AUG_EPOCHS = round(50 * len(items) / n_aug)
print(f"원본 {n_comp}장 + AI Hub {len(items) - n_comp}장 = {len(items)}장 → 재샘플링 후 {n_aug}장, 에포크 {AUG_EPOCHS}")
print("등장 이미지 수 최소 5개 클래스:", sorted(img_count.items(), key=lambda x: x[1])[:5])
print("클래스 수:", len(img_count))


# ---

# ## 4. 가리기 미리보기 (56종 외 알약 지우기)

# ### 4-1. v1: 단색 사각형 (대체됨 → 4-2)
#
# 단색 사각형이 티 나서 버림.

# In[21]:


# ── 가리기 미리보기: TL_1 후보 4장, 왼쪽=원본 / 오른쪽=가린 결과 (파일 저장 없음) ──
import json, zipfile, re, random
from pathlib import Path
from collections import defaultdict
import numpy as np
from PIL import Image, ImageDraw
from IPython.display import display

ROOT = Path("..").resolve()
DL   = ROOT / "data/external/aihub/download"
BASE = ROOT / "data/processed/team_baseline_yolo"
OURS = set(json.load(open(BASE / "class_map.json")).values())
PAD  = 0.10
random.seed(1); np.random.seed(1)

def expand(b, W, H):                                      # 가릴 영역: 박스를 그림자까지 넓힘
    x, y, w, h = b; px, py = w * PAD + 10, h * PAD + 10
    return int(max(0, x - px)), int(max(0, y - py)), int(min(W, x + w + px)), int(min(H, y + h + py))
def inter(a, b):
    return a[0] < b[2] and b[0] < a[2] and a[1] < b[3] and b[1] < a[3]
def mask_image(img, hide):                                # 주변 배경색(+약한 노이즈)으로 칠함
    a = np.asarray(img.convert("RGB")).astype(np.float32); H, W = a.shape[:2]
    for x0, y0, x1, y1 in hide:
        r0, s0, r1, s1 = max(0, x0 - 25), max(0, y0 - 25), min(W, x1 + 25), min(H, y1 + 25)
        ring = np.concatenate([a[s0:y0, r0:r1].reshape(-1, 3), a[y1:s1, r0:r1].reshape(-1, 3),
                               a[y0:y1, r0:x0].reshape(-1, 3), a[y0:y1, x1:r1].reshape(-1, 3)])
        a[y0:y1, x0:x1] = np.median(ring, 0) + np.random.normal(0, 1, (y1 - y0, x1 - x0, 3)) * np.minimum(ring.std(0), 8)
    return Image.fromarray(np.clip(a, 0, 255).astype(np.uint8))

izips, img_members = {}, {}                               # 이미지 zip 8개 전체를 파일 이름으로 색인
for iz in sorted(DL.rglob("[TV]S_*_조합.zip")):
    izips[iz.name] = zipfile.ZipFile(iz)
    for m in izips[iz.name].namelist():
        if m.endswith(".png") and not m.endswith("_index.png"):
            img_members[Path(m).stem] = (iz.name, m)

zl = zipfile.ZipFile(next(DL.rglob("TL_1_조합.zip")))
by_stem = defaultdict(list)                               # 이미지 stem → 알약별 json 경로들
for n in zl.namelist():
    parts = Path(n).parts
    if n.endswith(".json") and not parts[-1].startswith("._") and re.fullmatch(r"K-\d{6}", parts[-2]):
        by_stem[Path(n).stem].append(n)

cands = []
for stem, jn in by_stem.items():
    codes = {int(c) for c in stem.split("_")[0].split("-")[1:]}
    if not (codes & OURS) or codes <= OURS or stem not in img_members:
        continue
    if {int(Path(n).parts[-2][2:]) for n in jn} != codes:
        continue
    keep, hide, bad = [], [], False
    for n in jn:
        cid = int(Path(n).parts[-2][2:])
        d = json.loads(zl.read(n)); W, H = d["images"][0]["width"], d["images"][0]["height"]
        for a in d["annotations"]:
            if len(a["bbox"]) != 4 or a["bbox"][2] <= 0 or a["bbox"][3] <= 0:   # 빈/이상 박스 → 이미지 제외
                bad = True; continue
            x, y, w, h = a["bbox"]
            (keep.append((x, y, x + w, y + h)) if cid in OURS else hide.append(expand(a["bbox"], W, H)))
    if not bad and not any(inter(h_, k) for h_ in hide for k in keep):
        cands.append((stem, keep, hide))
print("TL_1 후보:", len(cands), "장")

for stem, keep, hide in random.sample(cands, min(4, len(cands))):
    izn, member = img_members[stem]
    orig = Image.open(izips[izn].open(member)).convert("RGB")
    masked = mask_image(orig, hide)
    o = orig.copy(); d = ImageDraw.Draw(o)
    for b in hide: d.rectangle(b, outline="red", width=5)     # 빨강 = 가릴 알약
    for b in keep: d.rectangle(b, outline="lime", width=5)    # 초록 = 남길 우리 알약
    both = Image.new("RGB", (o.width * 2, o.height)); both.paste(o, (0, 0)); both.paste(masked, (o.width, 0))
    print(stem, f"/ 남김 {len(keep)}개, 가림 {len(hide)}개")
    display(both.resize((both.width // 3, both.height // 3)))


# ### 4-2. v2: inpainting + 박스 이상 검사 ✅ 채택
#
# 박스 이상 기준: 빈 박스 / 짧은 변 < 40px / 비율 > 4 / 이미지 밖 ±5px 초과.
#
# **결과:** 1단계 316장 중 이상 2장, TL_1 후보 중 15장 제외.

# In[22]:


# ── 가리기 미리보기 v2: 박스 이상 검사 강화 + inpainting 가리기 (파일 저장 없음) ──
import json, zipfile, re, random
from pathlib import Path
from collections import defaultdict
import numpy as np, cv2
from PIL import Image, ImageDraw
from IPython.display import display

ROOT = Path("..").resolve()
DL   = ROOT / "data/external/aihub/download"
BASE = ROOT / "data/processed/team_baseline_yolo"
OURS = set(json.load(open(BASE / "class_map.json")).values())
PAD, MIN_SIDE, MAX_RATIO = 0.10, 40, 4.0
random.seed(1); np.random.seed(1)

def bad_box(b):                                           # 비었거나, 너무 작거나, 너무 가는 박스
    if len(b) != 4 or b[2] <= 0 or b[3] <= 0: return True
    return min(b[2], b[3]) < MIN_SIDE or max(b[2] / b[3], b[3] / b[2]) > MAX_RATIO
def expand(b, W, H):                                      # 가릴 영역: 박스를 그림자까지 넓힘
    x, y, w, h = b; px, py = w * PAD + 10, h * PAD + 10
    return int(max(0, x - px)), int(max(0, y - py)), int(min(W, x + w + px)), int(min(H, y + h + py))
def inter(a, b):
    return a[0] < b[2] and b[0] < a[2] and a[1] < b[3] and b[1] < a[3]
def mask_image(img, hide, s=8):                           # 축소 → inpainting → 확대 → 경계 부드럽게 합성
    a = np.asarray(img.convert("RGB")).copy(); H, W = a.shape[:2]
    m = np.zeros((H, W), np.uint8)
    for x0, y0, x1, y1 in hide: m[y0:y1, x0:x1] = 255
    small = cv2.resize(a, (W // s, H // s), interpolation=cv2.INTER_AREA)
    ms = cv2.dilate(cv2.resize(m, (W // s, H // s), interpolation=cv2.INTER_NEAREST), np.ones((3, 3), np.uint8))
    fill = cv2.resize(cv2.inpaint(small, ms, 5, cv2.INPAINT_TELEA), (W, H), interpolation=cv2.INTER_CUBIC).astype(np.float32)
    fill += np.random.normal(0, 2.0, fill.shape)          # 카메라 노이즈 비슷하게
    alpha = cv2.GaussianBlur(m.astype(np.float32) / 255, (21, 21), 0)[..., None]
    alpha = np.maximum(alpha, (m > 0)[..., None])         # 가릴 영역 안은 완전히 덮음
    out = a.astype(np.float32) * (1 - alpha) + fill * alpha
    return Image.fromarray(np.clip(out, 0, 255).astype(np.uint8))

# (A) 1단계 316장 안의 이상 박스 개수
ex = json.load(open(ROOT / "data/external/aihub/extra/extra_annotations.json"))
bad316 = {a["image_id"] for a in ex["annotations"] if bad_box(a["bbox"])}
print(f"(A) 1단계 316장 중 이상 박스가 있는 이미지: {len(bad316)}장")
for im in ex["images"]:
    if im["id"] in bad316: print("   ", im["file_name"])

# (B) 미리보기
izips, img_members = {}, {}
for iz in sorted(DL.rglob("[TV]S_*_조합.zip")):
    izips[iz.name] = zipfile.ZipFile(iz)
    for m in izips[iz.name].namelist():
        if m.endswith(".png") and not m.endswith("_index.png"):
            img_members[Path(m).stem] = (iz.name, m)
zl = zipfile.ZipFile(next(DL.rglob("TL_1_조합.zip")))
by_stem = defaultdict(list)
for n in zl.namelist():
    parts = Path(n).parts
    if n.endswith(".json") and not parts[-1].startswith("._") and re.fullmatch(r"K-\d{6}", parts[-2]):
        by_stem[Path(n).stem].append(n)

cands, n_bad = [], 0
for stem, jn in by_stem.items():
    codes = {int(c) for c in stem.split("_")[0].split("-")[1:]}
    if not (codes & OURS) or codes <= OURS or stem not in img_members:
        continue
    if {int(Path(n).parts[-2][2:]) for n in jn} != codes:
        continue
    keep, hide, bad = [], [], False
    for n in jn:
        cid = int(Path(n).parts[-2][2:])
        d = json.loads(zl.read(n)); W, H = d["images"][0]["width"], d["images"][0]["height"]
        for a in d["annotations"]:
            if bad_box(a["bbox"]): bad = True; continue
            x, y, w, h = a["bbox"]
            (keep.append((x, y, x + w, y + h)) if cid in OURS else hide.append(expand(a["bbox"], W, H)))
    if bad: n_bad += 1; continue
    if not any(inter(h_, k) for h_ in hide for k in keep):
        cands.append((stem, keep, hide))
print(f"(B) TL_1 후보: {len(cands)}장 / 이상 박스로 제외: {n_bad}장")
print("    방금 문제였던 이미지 제외됨:", "K-000250-004378-019552-038954_0_2_0_2_70_000_200" not in {c[0] for c in cands})

for stem, keep, hide in random.sample(cands, min(4, len(cands))):
    izn, member = img_members[stem]
    orig = Image.open(izips[izn].open(member)).convert("RGB")
    masked = mask_image(orig, hide)
    o = orig.copy(); d = ImageDraw.Draw(o)
    for b in hide: d.rectangle(b, outline="red", width=5)
    for b in keep: d.rectangle(b, outline="lime", width=5)
    both = Image.new("RGB", (o.width * 2, o.height)); both.paste(o, (0, 0)); both.paste(masked, (o.width, 0))
    print(stem, f"/ 남김 {len(keep)}개, 가림 {len(hide)}개")
    display(both.resize((both.width // 3, both.height // 3)))


# ## 5. 밤샘 파이프라인 v4 ⭐ 필수
#
# ① 가리기(inpainting, PAD 0.10+10px, 우리 알약 2개 이상, 클래스당 상한 250) → ② YOLO 데이터 → ③ 11s · 960 · 30에포크 학습 → ④ 제출 CSV
#
# **결과:** 후보 7,646장 → **선택 5,652장** (`extra_masked/`), 학습 6,188장, 02:47~09:42.
#
# **결론: Kaggle 0.74832** (`june_overnight_aihub_masked_s`). max_det 100으로 바꿔도 같은 점수.

# In[26]:


# ── 밤샘 파이프라인 v4: ① 2단계 추출(inpainting + 박스 검사(이미지 밖 포함) + 상한 250) → ② YOLO 데이터셋 → ③ 6시간 학습 → ④ 제출 CSV ──
import json, zipfile, re, csv, os, shutil, math, random, datetime as dt
from pathlib import Path
from collections import defaultdict, Counter
import numpy as np, cv2
from PIL import Image
from ultralytics import YOLO

ROOT  = Path("..").resolve()
DL    = ROOT / "data/external/aihub/download"
BASE  = ROOT / "data/processed/team_baseline_yolo"       # 대회 224장 (읽기만)
EXTRA = ROOT / "data/external/aihub/extra"               # 1단계 316장 (읽기만)
MASK  = ROOT / "data/external/aihub/extra_masked"        # 2단계 결과 (새 폴더, 모델 무관 형식)
AUG   = ROOT / "data/processed/exp_full_aihub_masked"    # YOLO 학습용 (새 폴더)
RUNS  = ROOT / "data/runs"
RUN   = "june_overnight_aihub_masked_s"
SUB   = ROOT / "data/submissions" / f"{RUN}.csv"
now = dt.datetime.now()
TRAIN_H, SEC_PER_IMG = 6.0, 0.14                          # 학습 목표 시간 / 이미지 1장 처리 시간(이번 학습 실측 1.1s ÷ 8장)
CAP, PAD, MIN_SIDE, MAX_RATIO, MIN_KEEP = 250, 0.10, 40, 4.0, 2   # 클래스 목표 박스 / 가릴 영역 확장 / 박스 검사 / 남길 우리 알약 최소 수
BANNED = {"TL_2_조합.zip", "TS_2_조합.zip"}
for p in [MASK, AUG, RUNS / RUN]:
    assert not p.exists(), f"이미 있음 → 지우고 다시: {p}"
print("시작:", now.strftime("%H:%M"))
random.seed(42); np.random.seed(42)

cmap = {int(k): v for k, v in json.load(open(BASE / "class_map.json")).items()}   # YOLO 번호 → K-코드
K2Y  = {v: k for k, v in cmap.items()}
OURS = set(K2Y)
cats = json.load(open(ROOT / "data/processed/team_baseline/train_annotations.json"))["categories"]

def bad_box(b, W, H):                                     # 비었거나, 이미지 밖이거나, 너무 작거나, 너무 가는 박스
    if len(b) != 4 or b[2] <= 0 or b[3] <= 0: return True
    x, y, w, h = b
    if x < -5 or y < -5 or x + w > W + 5 or y + h > H + 5: return True
    return min(w, h) < MIN_SIDE or max(w / h, h / w) > MAX_RATIO
def expand(b, W, H):                                      # 가릴 영역: 박스를 그림자까지 넓힘
    x, y, w, h = b; px, py = w * PAD + 10, h * PAD + 10
    return int(max(0, x - px)), int(max(0, y - py)), int(min(W, x + w + px)), int(min(H, y + h + py))
def inter(a, b):
    return a[0] < b[2] and b[0] < a[2] and a[1] < b[3] and b[1] < a[3]
def mask_image(img, hide, s=8):                           # 축소 → inpainting → 확대 → 경계 부드럽게 합성
    a = np.asarray(img.convert("RGB")).copy(); H, W = a.shape[:2]
    m = np.zeros((H, W), np.uint8)
    for x0, y0, x1, y1 in hide: m[y0:y1, x0:x1] = 255
    small = cv2.resize(a, (W // s, H // s), interpolation=cv2.INTER_AREA)
    ms = cv2.dilate(cv2.resize(m, (W // s, H // s), interpolation=cv2.INTER_NEAREST), np.ones((3, 3), np.uint8))
    fill = cv2.resize(cv2.inpaint(small, ms, 5, cv2.INPAINT_TELEA), (W, H), interpolation=cv2.INTER_CUBIC).astype(np.float32)
    fill += np.random.normal(0, 2.0, fill.shape)
    alpha = cv2.GaussianBlur(m.astype(np.float32) / 255, (21, 21), 0)[..., None]
    alpha = np.maximum(alpha, (m > 0)[..., None])
    out = a.astype(np.float32) * (1 - alpha) + fill * alpha
    return Image.fromarray(np.clip(out, 0, 255).astype(np.uint8))

# ── ① 2단계 추출 ──────────────────────────────────────────────
ex316 = json.load(open(EXTRA / "extra_annotations.json"))
WH316 = {im["id"]: (im["width"], im["height"]) for im in ex316["images"]}
bad316 = {a["image_id"] for a in ex316["annotations"] if bad_box(a["bbox"], *WH316[a["image_id"]])}   # 1단계 중 이상 박스 이미지 (학습 제외)
have = Counter()                                          # 현재 보유 박스 = 대회 224장 + 1단계(정상분)
for s in ["train", "val"]:
    for p in (BASE / "labels" / s).glob("*.txt"):
        for l in p.read_text().split("\n"):
            if l.strip(): have[cmap[int(l.split()[0])]] += 1
for a in ex316["annotations"]:
    if a["image_id"] not in bad316: have[a["category_id"]] += 1
used = {p.stem for p in (EXTRA / "train_images").glob("*.png")} | {p.stem for p in (ROOT / "data/raw/train_images").glob("*")}

izips, img_index = {}, {}                                 # 이미지 zip 전체를 파일 이름으로 색인
for iz in sorted(DL.rglob("[TV]S_*_조합.zip")):
    assert iz.name not in BANNED, f"금지 파일: {iz.name}"
    izips[iz.name] = zipfile.ZipFile(iz)
    for m in izips[iz.name].namelist():
        if m.endswith(".png") and not m.endswith("_index.png"):
            img_index[Path(m).stem] = (iz.name, m)

cands, drop = [], Counter()                               # (stem, 라벨zip, [(코드, json경로, json)], 가릴영역들)
for lz in sorted(DL.rglob("[TV]L_*_조합.zip")):
    assert lz.name not in BANNED, f"금지 파일: {lz.name}"
    zl = zipfile.ZipFile(lz)
    by_stem = defaultdict(list)
    for n in zl.namelist():
        parts = Path(n).parts
        if n.endswith(".json") and not parts[-1].startswith("._") and "__MACOSX" not in parts and re.fullmatch(r"K-\d{6}", parts[-2]):
            by_stem[Path(n).stem].append(n)
    for stem, jn in by_stem.items():
        codes = {int(c) for c in stem.split("_")[0].split("-")[1:]}
        if not (codes & OURS) or codes <= OURS or stem in used or stem not in img_index:
            continue
        if len(codes & OURS) < MIN_KEEP:
            drop["우리 알약 1개뿐"] += 1; continue
        if {int(Path(n).parts[-2][2:]) for n in jn} != codes:
            drop["라벨 누락"] += 1; continue
        try:
            docs = [json.loads(zl.read(n)) for n in jn]
        except json.JSONDecodeError:
            drop["json 깨짐"] += 1; continue
        W, H = docs[0]["images"][0]["width"], docs[0]["images"][0]["height"]
        pills, keep, hide, bad = [], [], [], False
        for n, d in zip(jn, docs):
            cid = int(Path(n).parts[-2][2:])
            for a in d["annotations"]:
                a["category_id"] = cid                    # AI Hub의 category_id(=1) → K-코드
                if bad_box(a["bbox"], W, H): bad = True; continue
                x, y, w, h = a["bbox"]
                (keep.append((x, y, x + w, y + h)) if cid in OURS else hide.append(expand(a["bbox"], W, H)))
            pills.append((cid, n, d))
        if bad:
            drop["박스 이상"] += 1; continue
        if any(inter(h_, k) for h_ in hide for k in keep):
            drop["가릴 영역이 우리 알약과 겹침"] += 1; continue
        cands.append((stem, lz.name, pills, hide))
print(f"후보 {len(cands)}장 / 제외 {dict(drop)} / 1단계 이상 박스 제외 {len(bad316)}장")

random.shuffle(cands)                                     # 희소 클래스부터 상한(CAP)까지 채우기
cnt, chosen, taken = Counter(have), [], set()
for c in sorted(OURS, key=lambda c: have[c]):
    for i, (stem, lzn, pills, hide) in enumerate(cands):
        if cnt[c] >= CAP: break
        if i in taken or c not in {p[0] for p in pills}: continue
        taken.add(i); chosen.append(cands[i])
        for cid, _, d in pills:
            if cid in OURS: cnt[cid] += len(d["annotations"])
print(f"선택 {len(chosen)}장 ({dt.datetime.now():%H:%M})")

(MASK / "train_images").mkdir(parents=True)
coco_images, coco_anns, manifest = [], [], []
for k, (stem, lzn, pills, hide) in enumerate(chosen, 1):
    izn, member = img_index[stem]
    with izips[izn].open(member) as f:
        mask_image(Image.open(f), hide).save(MASK / "train_images" / f"{stem}.png", compress_level=1)
    info = pills[0][2]["images"][0]
    img_id = len(coco_images) + 1
    coco_images.append({"id": img_id, "file_name": f"{stem}.png", "width": info["width"], "height": info["height"]})
    for cid, n, d in pills:
        if cid not in OURS: continue
        dst = MASK / "train_annotations" / Path(*Path(n).parts[-3:])      # 우리 알약 json만 저장 (원본 구조)
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_text(json.dumps(d, ensure_ascii=False, indent=2), encoding="utf-8")
        for a in d["annotations"]:
            x, y, w, h = a["bbox"]
            coco_anns.append({"id": len(coco_anns) + 1, "image_id": img_id, "category_id": cid,
                              "bbox": [x, y, w, h], "area": w * h, "iscrowd": 0})
    manifest.append({"file_name": f"{stem}.png", "label_zip": lzn, "image_zip": izn,
                     "category_ids": " ".join(str(c) for c, _, _ in pills if c in OURS),
                     "masked_ids": " ".join(str(c) for c, _, _ in pills if c not in OURS)})
    if k % 500 == 0:
        print(f"   가리기 진행 {k}/{len(chosen)} ({dt.datetime.now():%H:%M})")
json.dump({"images": coco_images, "annotations": coco_anns, "categories": cats},
          open(MASK / "extra_masked_annotations.json", "w"), ensure_ascii=False)
with open(MASK / "manifest.csv", "w", newline="", encoding="utf-8-sig") as f:
    w = csv.DictWriter(f, fieldnames=list(manifest[0])); w.writeheader(); w.writerows(manifest)
print(f"① 추출 완료: {len(coco_images)}장, 박스 {len(coco_anns)}개 ({dt.datetime.now():%H:%M})")
print("   클래스별 최종 박스(적은 5개):", sorted(cnt.items(), key=lambda x: x[1])[:5])

# ── ② YOLO 데이터셋 (224 + 316(정상분) + 2단계, 같은 재샘플링 규칙) ──────
def link(src, dst):
    try: os.link(src, dst)
    except OSError: shutil.copy2(src, dst)
def coco_items(folder, coco, skip=()):
    g = defaultdict(list)
    for a in coco["annotations"]: g[a["image_id"]].append(a)
    out = []
    for im in coco["images"]:
        if im["id"] in skip: continue
        W, H = im["width"], im["height"]; lines = []
        for a in g[im["id"]]:
            x, y, w, h = a["bbox"]; x0, y0, x1, y1 = max(0, x), max(0, y), min(W, x + w), min(H, y + h)
            lines.append(f"{K2Y[a['category_id']]} {(x0+x1)/2/W:.6f} {(y0+y1)/2/H:.6f} {(x1-x0)/W:.6f} {(y1-y0)/H:.6f}")
        out.append((Path(im["file_name"]).stem, folder / "train_images" / im["file_name"], lines))
    return out

items = []
for s in ["train", "val"]:
    for p in sorted((BASE / "labels" / s).glob("*.txt")):
        items.append((p.stem, next((BASE / "images" / s).glob(p.stem + ".*")), p.read_text().strip().splitlines()))
items += coco_items(EXTRA, ex316, bad316)
items += coco_items(MASK, json.load(open(MASK / "extra_masked_annotations.json")))

img_count = Counter(c for _, _, ls in items for c in {int(l.split()[0]) for l in ls})
for d in ["images/train", "labels/train", "images/val", "labels/val"]:
    (AUG / d).mkdir(parents=True)
n_aug = 0
for name, img, lines in items:
    rep = min(3, max(math.ceil(9 / img_count[int(l.split()[0])]) for l in lines))
    for i in range(rep):
        nm = name if i == 0 else f"{name}_rs{i}"
        link(img, AUG / "images/train" / f"{nm}{img.suffix}")
        (AUG / "labels/train" / f"{nm}.txt").write_text("\n".join(lines) + "\n"); n_aug += 1
for p in (BASE / "labels/val").glob("*.txt"):
    img = next((BASE / "images/val").glob(p.stem + ".*"))
    link(img, AUG / "images/val" / img.name); link(p, AUG / "labels/val" / p.name)
yaml = [f'path: "{AUG}"' if l.startswith("path:") else l for l in (BASE / "data.yaml").read_text().splitlines()]
(AUG / "data.yaml").write_text("\n".join(yaml) + "\n")
print(f"② 데이터셋: {len(items)}장 → 재샘플링 후 {n_aug}장, 클래스 {len(img_count)}개, 최소 등장 {min(img_count.values())}장")

# ── ③ 학습: 약 6시간에 맞춘 에포크 (30 고정) ─────────
EPOCHS = 30                                               # 에포크 고정
end = dt.datetime.now() + dt.timedelta(seconds=EPOCHS * n_aug * SEC_PER_IMG)
print(f"③ 학습: {n_aug}장 × {EPOCHS}에포크, 예상 종료 {end:%m-%d %H:%M} ({dt.datetime.now():%H:%M} 시작)")
YOLO("yolo11s.pt").train(data=str(AUG / "data.yaml"), epochs=EPOCHS, imgsz=960, batch=8,
                         seed=42, deterministic=True, fliplr=0.0, val=False,
                         project=str(RUNS), name=RUN, device="mps")

# ── ④ 제출 CSV (0.68211 때와 같은 추론 설정) ─────────────────────
model = YOLO(str(RUNS / RUN / "weights/last.pt"))
rows, n_img = [], 0
for r in model.predict(source=str(ROOT / "data/raw/test_images"), imgsz=960, conf=0.001,
                       iou=0.7, max_det=4, device="mps", stream=True, verbose=False):
    n_img += 1; H, W = r.orig_shape
    for (x1, y1, x2, y2), c, s in zip(r.boxes.xyxy.tolist(), r.boxes.cls.tolist(), r.boxes.conf.tolist()):
        x1, y1, x2, y2 = max(0, x1), max(0, y1), min(W, x2), min(H, y2)
        rows.append([len(rows) + 1, int(Path(r.path).stem), cmap[int(c)],
                     round(x1, 2), round(y1, 2), round(x2 - x1, 2), round(y2 - y1, 2), round(s, 5)])
SUB.parent.mkdir(parents=True, exist_ok=True)
with open(SUB, "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["annotation_id", "image_id", "category_id", "bbox_x", "bbox_y", "bbox_w", "bbox_h", "score"])
    w.writerows(rows)
print(f"④ 완료 ({dt.datetime.now():%H:%M}): 테스트 {n_img}장, 박스 {len(rows)}개 → {SUB}")


# ## 6. 제출 CSV

# ### 6-1. max_det 4 (기본)
#
# **결과:** 3,292박스, 이미지당 3개 76장 / 4개 766장 → `june_overnight_aihub_masked_s.csv`
#
# **결론: Kaggle 0.74832**

# In[27]:


# ── 학습된 모델로 테스트 842장 예측 → Kaggle 제출 CSV ──
import json, csv
from pathlib import Path
from collections import Counter
from ultralytics import YOLO

ROOT    = Path("..").resolve()
WEIGHTS = ROOT / "data/runs/june_overnight_aihub_masked_s/weights/last.pt"   # 사용할 모델
SUB     = ROOT / "data/submissions/june_overnight_aihub_masked_s.csv"        # 저장할 CSV
cmap = {int(k): v for k, v in json.load(open(ROOT / "data/processed/team_baseline_yolo/class_map.json")).items()}  # YOLO 번호 → K-코드

model = YOLO(str(WEIGHTS))
rows, n_img = [], 0
for r in model.predict(source=str(ROOT / "data/raw/test_images"), imgsz=960, conf=0.001,
                       iou=0.7, max_det=4, device="mps", stream=True, verbose=False):
    n_img += 1
    H, W = r.orig_shape
    image_id = int(Path(r.path).stem)                                  # 테스트 파일명 = image_id
    for (x1, y1, x2, y2), c, s in zip(r.boxes.xyxy.tolist(), r.boxes.cls.tolist(), r.boxes.conf.tolist()):
        x1, y1, x2, y2 = max(0, x1), max(0, y1), min(W, x2), min(H, y2)   # 이미지 밖은 잘라냄
        rows.append([len(rows) + 1, image_id, cmap[int(c)],
                     round(x1, 2), round(y1, 2), round(x2 - x1, 2), round(y2 - y1, 2), round(s, 5)])

SUB.parent.mkdir(parents=True, exist_ok=True)
with open(SUB, "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["annotation_id", "image_id", "category_id", "bbox_x", "bbox_y", "bbox_w", "bbox_h", "score"])
    w.writerows(rows)

per_img = Counter(r[1] for r in rows)
print(f"테스트 {n_img}장, 박스 {len(rows)}개 → {SUB}")
print("이미지당 박스 수 분포:", dict(sorted(Counter(per_img.values()).items())),
      "/ 예측 없는 이미지:", n_img - len(per_img))


# ### 6-2. max_det 100 (박스 제한 해제)
#
# **결과:** 4,432박스 (이미지당 평균 5.3개) → `june_overnight_aihub_masked_s_maxdet100.csv`
#
# **결론: Kaggle 0.74832 (같음)** → 추가 박스 중 맞힌 게 없음. max_det 4로 충분.

# In[28]:


# ── 같은 모델, 박스 제한만 해제(max_det=100) → 새 제출 CSV ──
import json, csv
from pathlib import Path
from collections import Counter
from ultralytics import YOLO

ROOT    = Path("..").resolve()
WEIGHTS = ROOT / "data/runs/june_overnight_aihub_masked_s/weights/last.pt"
SUB     = ROOT / "data/submissions/june_overnight_aihub_masked_s_maxdet100.csv"   # 기존 파일은 그대로 둠
cmap = {int(k): v for k, v in json.load(open(ROOT / "data/processed/team_baseline_yolo/class_map.json")).items()}

model = YOLO(str(WEIGHTS))
rows, n_img = [], 0
for r in model.predict(source=str(ROOT / "data/raw/test_images"), imgsz=960, conf=0.001,
                       iou=0.7, max_det=100, device="mps", stream=True, verbose=False):
    n_img += 1
    H, W = r.orig_shape
    image_id = int(Path(r.path).stem)
    for (x1, y1, x2, y2), c, s in zip(r.boxes.xyxy.tolist(), r.boxes.cls.tolist(), r.boxes.conf.tolist()):
        x1, y1, x2, y2 = max(0, x1), max(0, y1), min(W, x2), min(H, y2)
        rows.append([len(rows) + 1, image_id, cmap[int(c)],
                     round(x1, 2), round(y1, 2), round(x2 - x1, 2), round(y2 - y1, 2), round(s, 5)])

with open(SUB, "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["annotation_id", "image_id", "category_id", "bbox_x", "bbox_y", "bbox_w", "bbox_h", "score"])
    w.writerows(rows)

per_img = Counter(r[1] for r in rows)
print(f"테스트 {n_img}장, 박스 {len(rows)}개 (이미지당 평균 {len(rows)/n_img:.1f}개) → {SUB}")
print(f"파일 크기: {SUB.stat().st_size/1024:.0f} KB")
