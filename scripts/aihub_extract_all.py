"""AI Hub 조합 사진을 PR #29(Hoya-00님)와 같은 조건으로 학습용으로 만든다.

조건 (PR #29 screen_aihub_original.py 기준)
1. 받은 묶음(TS_1, TS_3, TS_4, TS_6, VS_1)의 모든 조합 사진이 후보다 (56종 비율로 고르지 않는다).
2. 알약을 지우지 않는다. 56종이 아닌 알약도 자기 약 코드를 클래스로 붙인다.
3. 라벨 검사: 깨진 json, 박스 누락·이미지 밖 좌표, 파일명 알약과 박스 불일치, 중복 박스가 있으면 뺀다.
4. 팀 검증 사진과 알약 조합이 같은 사진, Kaggle train과 같은 파일 이름·같은 파일은 뺀다.
5. Kaggle test·팀 검증과 DCT 지문 거리가 10 이하인 사진은 '비슷한 사진'으로 표시한다.
   - annotations_nosim.json: 비슷한 사진 제외 (H1, PR #29와 같은 조건)
   - annotations.json: 비슷한 사진 포함 (H2)
   두 파일이 images/ 폴더를 같이 쓴다.

사용 금지 파일(TL_2_조합, TS_2_조합)은 읽지 않는다.

실행 (저장소 루트):
    python scripts/aihub_extract_all.py --labels-dir ../labels --images-dir ../images
결과: data/external/aihub_all/{images/, annotations.json, annotations_nosim.json, report.json}
"""

import argparse
import hashlib
import io
import json
import zipfile
from collections import Counter, defaultdict
from pathlib import Path

from aihub_extract_clean import (RAW, ROOT, TEAM_TRAIN, SIMILAR_THRESHOLD, MultiPartFile, archive_source,
                                 build_record, check_forbidden, dct_fingerprint, find_archives, is_junk,
                                 nearest_reference, pill_codes, similarity_references)

ID_OFFSET = 3_000_000  # 다른 외부 데이터 id와 겹치지 않게


def collect_all(label_zip):
    """모든 조합 사진의 라벨 json을 사진별로 모은다. 깨진 json이 있는 사진은 뺀다."""
    per_image, broken = defaultdict(list), set()
    with zipfile.ZipFile(label_zip) as archive:
        for name in archive.namelist():
            if not name.endswith(".json") or is_junk(name):
                continue
            image_name = Path(name).stem + ".png"
            try:
                per_image[image_name].append(json.loads(archive.read(name).decode("utf-8")))
            except (json.JSONDecodeError, UnicodeDecodeError):
                broken.add(image_name)
    for image_name in broken:
        per_image.pop(image_name, None)
    return per_image, len(broken)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--labels-dir", type=Path, required=True)
    parser.add_argument("--images-dir", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=ROOT / "data/external/aihub_all")
    args = parser.parse_args()

    team = json.loads(TEAM_TRAIN.read_text(encoding="utf-8"))
    our_classes = {c["id"] for c in team["categories"]}
    split = json.loads((ROOT / "config/train_val_split.json").read_text(encoding="utf-8"))
    validation_groups = {tuple(sorted(pill_codes(n))) for n in split["validation"]}
    train_names = {p.name for p in (RAW / "train_images").glob("*.png")}
    competition_md5 = {hashlib.md5(p.read_bytes()).hexdigest(): f"{p.parent.name}/{p.name}"
                       for folder in ("train_images", "test_images") for p in (RAW / folder).glob("*.png")}
    references = similarity_references()

    label_zips = find_archives(args.labels_dir)
    image_parts = find_archives(args.images_dir)
    check_forbidden(label_zips, image_parts)

    out_images = args.out / "images"
    out_images.mkdir(parents=True, exist_ok=True)
    excluded, per_archive, nearest_kind = Counter(), {}, Counter()
    records = []  # (image_name, size, boxes, similar, source)
    for image_key in sorted(image_parts):
        label_key = image_key.replace("TS_", "TL_").replace("VS_", "VL_")
        if label_key not in label_zips:
            continue
        labels, broken = collect_all(archive_source(label_zips[label_key]))
        excluded["깨진 라벨 json"] += broken
        candidates = []
        for image_name, jsons in labels.items():
            size, boxes, problems = build_record(image_name, jsons)
            if problems:
                excluded["라벨 오류"] += 1
            elif tuple(sorted(pill_codes(image_name))) in validation_groups:
                excluded["팀 검증과 같은 알약 조합"] += 1
            elif image_name in train_names:
                excluded["Kaggle train과 같은 파일 이름"] += 1
            else:
                candidates.append((image_name, size, boxes))
        saved = similar = 0
        with zipfile.ZipFile(io.BufferedReader(MultiPartFile(image_parts[image_key]), 1 << 20)) as archive:
            members = {Path(n).name: n for n in archive.namelist() if n.endswith(".png") and not is_junk(n)}
            for image_name, size, boxes in candidates:
                if image_name not in members:
                    excluded["이미지 zip에 사진 없음"] += 1
                    continue
                data = archive.read(members[image_name])
                if hashlib.md5(data).hexdigest() in competition_md5:
                    excluded["대회 사진과 같은 파일"] += 1
                    continue
                distance, ref = nearest_reference(dct_fingerprint(data), references)
                is_similar = distance <= SIMILAR_THRESHOLD
                if is_similar:
                    similar += 1
                    nearest_kind[ref.split("/")[0]] += 1
                (out_images / image_name).write_bytes(data)
                records.append((image_name, size, boxes, is_similar, image_key))
                saved += 1
        per_archive[image_key] = {"labels": len(labels), "label_ok": len(candidates), "saved": saved,
                                  "similar": similar}
        print(f"{image_key}: 라벨 {len(labels)} → 검사 통과 {len(candidates)} → 저장 {saved} "
              f"(그중 비슷한 사진 {similar})", flush=True)

    def to_coco(rows):
        coco = {"images": [], "annotations": [], "categories": list(team["categories"])}
        extra = set()
        image_id = ann_id = ID_OFFSET
        for image_name, size, boxes, _, source in rows:
            image_id += 1
            coco["images"].append({"id": image_id, "file_name": image_name, "width": size[0],
                                   "height": size[1], "source": source})
            for box in boxes:
                ann_id += 1
                x, y, w, h = box["bbox"]
                coco["annotations"].append({"area": w * h, "iscrowd": 0, "bbox": [x, y, w, h],
                                            "category_id": box["category_id"], "ignore": 0,
                                            "segmentation": [], "id": ann_id, "image_id": image_id})
                if box["category_id"] not in our_classes:
                    extra.add(box["category_id"])
        coco["categories"] += [{"id": c, "name": f"K-{c:06d}", "supercategory": "extra"} for c in sorted(extra)]
        present = {a["category_id"] for a in coco["annotations"]}
        return coco, {"images": len(coco["images"]), "boxes": len(coco["annotations"]),
                      "our_classes_present": len(present & our_classes), "extra_classes": len(extra),
                      "total_classes_with_team": len(our_classes | extra)}

    summary = {}
    for name, rows in (("annotations", records), ("annotations_nosim", [r for r in records if not r[3]])):
        coco, summary[name] = to_coco(rows)
        (args.out / f"{name}.json").write_text(json.dumps(coco, ensure_ascii=False), encoding="utf-8")
    report = {"excluded": dict(excluded), "per_archive": per_archive, "similar_nearest": dict(nearest_kind),
              "similar_threshold": SIMILAR_THRESHOLD, "summary": summary}
    (args.out / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print("\n요약:", json.dumps(summary, ensure_ascii=False))
    print("제외:", dict(excluded))
    print("비슷한 사진의 가장 가까운 기준:", dict(nearest_kind))
    print("결과 폴더:", args.out)


if __name__ == "__main__":
    main()
