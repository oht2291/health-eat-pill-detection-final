"""AI Hub 경구약제 '조합' 데이터의 '섞인 사진'(우리 56종 + 다른 알약)을 학습용으로 만든다.

aihub_extract_clean.py는 '사진 속 알약이 전부 56종'인 사진만 썼다 (310장, 15종).
이 스크립트는 56종이 1개 이상 들어 있는 나머지 사진에서
1. 56종이 아닌 알약을 박스보다 조금 넓게 지우고, 주변 배경으로 채운다 (OpenCV 인페인팅).
   그대로 두면 모델이 '이 알약은 배경'이라고 잘못 배우기 때문이다.
2. 지울 알약이 우리 알약과 붙어 있는 사진은 우리 알약이 같이 망가지므로 뺀다.
3. 라벨 검사(박스 누락·이미지 밖 좌표·중복 박스)는 aihub_extract_clean.py와 같다.
4. 팀 train(+깨끗한 사진)에서 박스가 적은 알약부터, 클래스마다 --target개가 될 때까지만 사진을 고른다.
   (전부 쓰면 수천 장이라 학습이 몇 시간 걸린다)
5. 대회 test/train 사진과 중복 검사를 한다.

사용 금지 파일(TL_2_조합, TS_2_조합)은 읽지 않는다.

옵션
- --keep-others: 56종이 아닌 알약을 지우지 않고, 자기 약 코드를 클래스로 붙여 그대로 둔다
  (클래스 확장 실험). 학습은 전체 클래스로 하고 제출할 때 56종만 남긴다 (frcnn_train.py가 처리).
- --exclude-similar: Kaggle test·팀 검증 사진과 DCT 지문 거리가 10 이하인 사진을 고르기 전에 뺀다
  (PR #29와 같은 기준).

실행 (저장소 루트):
    # 확인용 견본 8장만 (원본 | 지운 사진 나란히)
    python scripts/aihub_extract_mixed.py --labels-dir ../labels --images-dir ../images --sample 8
    # 전체
    python scripts/aihub_extract_mixed.py --labels-dir ../labels --images-dir ../images
결과: data/external/aihub_mixed/{images/, annotations.json, report.json, preview/}
"""

import argparse
import hashlib
import io
import json
import random
import zipfile
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw

from aihub_extract_clean import (RAW, ROOT, TEAM_TRAIN, MultiPartFile, archive_source, average_hash, build_record,
                                 SIMILAR_THRESHOLD, check_forbidden, dct_fingerprint, find_archives, hamming,
                                 is_junk, nearest_reference, pill_codes, similarity_references)

ID_OFFSET = 2_000_000  # 팀(작은 수)·깨끗한 사진(1,000,000~)과 id가 겹치지 않게
MARGIN = 14            # 지울 때 박스를 넓히는 픽셀 (그림자·테두리까지 지우기 위해)


def collect_mixed(label_zip, our_classes):
    """56종이 1개 이상이고 56종이 아닌 알약도 있는 사진의 라벨 json(모든 알약)을 사진별로 모은다."""
    per_image, broken = defaultdict(list), set()
    with zipfile.ZipFile(label_zip) as archive:
        for name in archive.namelist():
            if not name.endswith(".json") or is_junk(name):
                continue
            image_name = Path(name).stem + ".png"
            codes = pill_codes(image_name)
            ours = sum(code in our_classes for code in codes)
            if 0 < ours < len(codes):
                try:
                    per_image[image_name].append(json.loads(archive.read(name).decode("utf-8")))
                except (json.JSONDecodeError, UnicodeDecodeError):
                    broken.add(image_name)  # AI Hub 원본에 깨진 json이 있다 → 그 사진은 쓰지 않는다
    for image_name in broken:
        per_image.pop(image_name, None)
    return per_image, len(broken)


def expand(box, margin, width, height):
    x, y, w, h = box
    return [max(0, int(x - margin)), max(0, int(y - margin)),
            min(width, int(x + w + margin)), min(height, int(y + h + margin))]


def overlaps(a, b):
    return min(a[2], b[2]) > max(a[0], b[0]) and min(a[3], b[3]) > max(a[1], b[1])


def erase_others(png_bytes, keep_boxes, erase_boxes):
    """56종이 아닌 알약을 지운 PNG bytes. 지울 영역이 우리 알약과 겹치면 None."""
    image = cv2.imdecode(np.frombuffer(png_bytes, np.uint8), cv2.IMREAD_COLOR)
    height, width = image.shape[:2]
    keep = [expand(b, 4, width, height) for b in keep_boxes]
    mask = np.zeros((height, width), np.uint8)
    for box in erase_boxes:
        x1, y1, x2, y2 = expand(box, MARGIN, width, height)
        if any(overlaps((x1, y1, x2, y2), k) for k in keep):
            return None
        mask[y1:y2, x1:x2] = 255
    # 인페인팅은 작은 사진에서 하고(빠르고 매끈함) 지운 영역만 원본에 붙인다
    scale = 0.25
    small = cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    small_mask = cv2.resize(mask, (small.shape[1], small.shape[0]), interpolation=cv2.INTER_NEAREST)
    filled = cv2.inpaint(small, small_mask, 7, cv2.INPAINT_TELEA)
    filled = cv2.resize(filled, (width, height), interpolation=cv2.INTER_CUBIC)
    # 사진의 미세한 질감을 흉내 내는 약한 잡음
    noise = np.random.default_rng(0).normal(0, 1.5, filled.shape)
    filled = np.clip(filled.astype(np.float32) + noise, 0, 255).astype(np.uint8)
    soft = cv2.GaussianBlur(mask, (15, 15), 0).astype(np.float32)[..., None] / 255.0
    out = (image * (1 - soft) + filled * soft).astype(np.uint8)
    return cv2.imencode(".png", out)[1].tobytes()


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--labels-dir", type=Path, required=True)
    parser.add_argument("--images-dir", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=ROOT / "data/external/aihub_mixed")
    parser.add_argument("--clean", type=Path, default=ROOT / "data/external/aihub_clean/annotations.json",
                        help="이미 쓰는 깨끗한 사진 COCO (클래스별 개수 계산에 포함)")
    parser.add_argument("--target", type=int, default=100, help="클래스마다 채울 박스 수 (팀+깨끗한+섞인 합계)")
    parser.add_argument("--sample", type=int, default=0, help="0보다 크면 확인용 견본만 이만큼 만든다")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--keep-others", action="store_true", help="56종이 아닌 알약을 지우지 않고 추가 클래스로 둔다")
    parser.add_argument("--exclude-similar", action="store_true",
                        help="Kaggle test·팀 검증과 비슷한 사진(DCT 지문 거리 ≤ 10)을 고르기 전에 뺀다")
    args = parser.parse_args()

    team = json.loads(TEAM_TRAIN.read_text(encoding="utf-8"))
    categories = team["categories"]
    our_classes = {c["id"] for c in categories}
    have = Counter(a["category_id"] for a in team["annotations"])
    if args.clean.exists():
        have.update(a["category_id"] for a in json.loads(args.clean.read_text(encoding="utf-8"))["annotations"])

    label_zips = find_archives(args.labels_dir)
    image_parts = find_archives(args.images_dir)
    check_forbidden(label_zips, image_parts)

    # 1) 후보 모으기 + 라벨 검사 (이미지를 받은 파일만)
    candidates, report = [], {"excluded": Counter(), "per_archive": {}}
    for image_key in sorted(image_parts):
        label_key = image_key.replace("TS_", "TL_").replace("VS_", "VL_")
        if label_key not in label_zips:
            continue
        labels, broken = collect_mixed(archive_source(label_zips[label_key]), our_classes)
        report["excluded"]["깨진 라벨 json"] += broken
        ok = 0
        for image_name, jsons in labels.items():
            size, boxes, problems = build_record(image_name, jsons)
            if problems:
                report["excluded"]["라벨 오류"] += 1
                continue
            candidates.append((image_key, image_name, size, boxes))
            ok += 1
        report["per_archive"][image_key] = {"mixed_labels": len(labels), "label_ok": ok}
        print(f"{image_key}: 섞인 사진 라벨 {len(labels)} → 라벨 검사 통과 {ok}", flush=True)

    # 1-1) test·검증과 비슷한 사진 빼기 (선택 전에 빼야 그만큼 다른 사진으로 채운다)
    if args.exclude_similar:
        references = similarity_references()
        by_key = defaultdict(list)
        for item in candidates:
            by_key[item[0]].append(item)
        kept, nearest_kind = [], Counter()
        for image_key, items in sorted(by_key.items()):
            with zipfile.ZipFile(io.BufferedReader(MultiPartFile(image_parts[image_key]), 1 << 20)) as archive:
                members = {Path(n).name: n for n in archive.namelist() if n.endswith(".png") and not is_junk(n)}
                for item in items:
                    if item[1] not in members:
                        continue
                    distance, ref = nearest_reference(dct_fingerprint(archive.read(members[item[1]])), references)
                    if distance <= SIMILAR_THRESHOLD:
                        nearest_kind[ref.split("/")[0]] += 1
                    else:
                        kept.append(item)
            print(f"{image_key}: 비슷한 사진 검사 끝 (누적 통과 {len(kept)})", flush=True)
        report["excluded"]["test·검증과 비슷한 사진"] = len(candidates) - len(kept)
        report["similar_nearest"] = dict(nearest_kind)
        print(f"비슷한 사진 제외: {len(candidates)} → {len(kept)}장 (가장 가까운 기준: {dict(nearest_kind)})", flush=True)
        candidates = kept

    # 2) 부족한 클래스부터 채우기: 사진 순서를 섞고, '아직 target 미만인 우리 알약'이 많은 사진부터 고른다
    random.Random(args.seed).shuffle(candidates)
    count = Counter(have)
    chosen = []
    remaining = candidates
    while remaining:
        def gain(item):
            return sum(1 for b in item[3] if b["category_id"] in our_classes and count[b["category_id"]] < args.target)

        def ours(item):   # 같은 gain이면 우리 알약이 많이 남는 사진(test처럼 복잡한 사진)을 먼저
            return sum(1 for b in item[3] if b["category_id"] in our_classes)
        remaining.sort(key=lambda item: (gain(item), ours(item)), reverse=True)
        if gain(remaining[0]) == 0:
            break
        # 한 번에 조금씩 골라 정렬 비용을 줄인다
        batch, remaining = remaining[:20], remaining[20:]
        for item in batch:
            if gain(item) > 0:
                chosen.append(item)
                count.update(b["category_id"] for b in item[3] if b["category_id"] in our_classes)
    print(f"선택: 후보 {len(candidates)}장 중 {len(chosen)}장 (클래스당 목표 {args.target}개)", flush=True)
    if args.sample:
        chosen = chosen[:: max(1, len(chosen) // args.sample)][: args.sample]

    # 3) 이미지 꺼내기 + 다른 알약 지우기
    out_images = args.out / ("sample" if args.sample else "images")
    out_images.mkdir(parents=True, exist_ok=True)
    preview = args.out / "preview"
    preview.mkdir(exist_ok=True)
    coco = {"images": [], "annotations": [], "categories": list(categories)}
    extra_classes = set()
    image_id, ann_id = ID_OFFSET, ID_OFFSET
    by_archive = defaultdict(list)
    for item in chosen:
        by_archive[item[0]].append(item)
    previews = 0
    for image_key, items in sorted(by_archive.items()):
        source = MultiPartFile(image_parts[image_key])
        with zipfile.ZipFile(io.BufferedReader(source, 1 << 20)) as archive:
            members = {Path(n).name: n for n in archive.namelist() if n.endswith(".png") and not is_junk(n)}
            for _, image_name, size, boxes in items:
                if image_name not in members:
                    report["excluded"]["이미지 zip에 사진 없음"] += 1
                    continue
                keep = [b for b in boxes if b["category_id"] in our_classes]
                erase = [b for b in boxes if b["category_id"] not in our_classes]
                original = archive.read(members[image_name])
                if args.keep_others:     # 지우지 않고 다른 알약도 라벨로 남긴다
                    edited, keep, erase = original, boxes, []
                    extra_classes.update(b["category_id"] for b in boxes if b["category_id"] not in our_classes)
                else:
                    edited = erase_others(original, [b["bbox"] for b in keep], [b["bbox"] for b in erase])
                if edited is None:
                    report["excluded"]["지울 알약이 우리 알약과 붙어 있음"] += 1
                    continue
                (out_images / image_name).write_bytes(edited)
                image_id += 1
                coco["images"].append({"id": image_id, "file_name": image_name, "width": size[0],
                                       "height": size[1], "source": image_key,
                                       "erased": [b["category_id"] for b in erase]})
                for box in keep:
                    ann_id += 1
                    x, y, w, h = box["bbox"]
                    coco["annotations"].append({"area": w * h, "iscrowd": 0, "bbox": [x, y, w, h],
                                                "category_id": box["category_id"], "ignore": 0,
                                                "segmentation": [], "id": ann_id, "image_id": image_id})
                if previews < (args.sample or 8):
                    left = Image.open(io.BytesIO(original)).convert("RGB")
                    right = Image.open(io.BytesIO(edited)).convert("RGB")
                    draw_l, draw_r = ImageDraw.Draw(left), ImageDraw.Draw(right)
                    for b in erase:
                        x, y, w, h = b["bbox"]
                        draw_l.rectangle([x, y, x + w, y + h], outline=(255, 160, 0), width=5)
                    for b in keep:
                        x, y, w, h = b["bbox"]
                        color = (255, 0, 0) if b["category_id"] in our_classes else (255, 160, 0)
                        draw_r.rectangle([x, y, x + w, y + h], outline=color, width=4)
                        draw_r.text((x + 6, y + 6), str(b["category_id"]), fill=color)
                    pair = Image.new("RGB", (left.width * 2 + 20, left.height), "white")
                    pair.paste(left, (0, 0))
                    pair.paste(right, (left.width + 20, 0))
                    pair.thumbnail((1400, 1400))
                    pair.save(preview / image_name.replace(".png", "_before_after.jpg"), quality=85)
                    previews += 1
        source.close()
        print(f"{image_key}: 저장 {sum(1 for r in coco['images'] if r['source'] == image_key)}장", flush=True)

    # 4) 대회 사진과 중복 검사
    duplicates = []
    if not args.sample:
        competition = {}
        for folder in ("test_images", "train_images"):
            for path in sorted((RAW / folder).glob("*.png")):
                data = path.read_bytes()
                competition[f"{folder}/{path.name}"] = (hashlib.md5(data).hexdigest(),
                                                        average_hash(Image.open(io.BytesIO(data))))
        md5_index = {md5: key for key, (md5, _) in competition.items()}
        for record in coco["images"]:
            data = (out_images / record["file_name"]).read_bytes()
            md5, ahash = hashlib.md5(data).hexdigest(), average_hash(Image.open(io.BytesIO(data)))
            if md5 in md5_index:
                duplicates.append({"file": record["file_name"], "match": md5_index[md5], "type": "동일 파일"})
                continue
            best = min(competition.items(), key=lambda item: hamming(ahash, item[1][1]))
            if hamming(ahash, best[1][1]) <= 10:
                duplicates.append({"file": record["file_name"], "match": best[0],
                                   "type": f"거의 같은 사진(거리 {hamming(ahash, best[1][1])})"})

    coco["categories"] += [{"id": c, "name": f"K-{c:06d}", "supercategory": "extra"} for c in sorted(extra_classes)]
    final = Counter(have)
    final.update(a["category_id"] for a in coco["annotations"])
    report["excluded"] = dict(report["excluded"])
    report["duplicates_with_competition"] = duplicates
    report["summary"] = {"images": len(coco["images"]), "boxes": len(coco["annotations"]),
                         "classes_present": len({a["category_id"] for a in coco["annotations"]}),
                         "extra_classes": len(extra_classes),
                         "duplicates_with_competition": len(duplicates),
                         "classes_below_target_after": sorted(c for c in our_classes if final[c] < args.target)}
    report["class_boxes_before_after"] = {c: [have[c], final[c]] for c in sorted(our_classes)}
    name = "sample" if args.sample else "annotations"
    (args.out / f"{name}.json").write_text(json.dumps(coco, ensure_ascii=False), encoding="utf-8")
    (args.out / f"report_{name}.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print("\n요약:", json.dumps(report["summary"], ensure_ascii=False))
    print("제외:", report["excluded"])
    print("결과 폴더:", args.out)


if __name__ == "__main__":
    main()
