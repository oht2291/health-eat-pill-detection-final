"""외부 데이터 COCO에서 Kaggle test·팀 검증 사진과 비슷한 사진(DCT 지문 거리 ≤ 10)을 뺀다.

PR #29(screen_aihub_original.py)와 같은 지문 계산과 기준이다.
결과는 <원래 이름>_nosim.json으로 같은 폴더에 저장한다.

예시 (저장소 루트):
    python scripts/aihub_similar_filter.py --coco data/external/aihub_clean/annotations_qa.json
"""
import argparse
import json
from collections import Counter
from pathlib import Path

from aihub_extract_clean import SIMILAR_THRESHOLD, dct_fingerprint, nearest_reference, similarity_references


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--coco", type=Path, required=True)
    args = parser.parse_args()

    coco = json.loads(args.coco.read_text(encoding="utf-8"))
    references = similarity_references()
    keep, nearest = set(), Counter()
    for image in coco["images"]:
        data = (args.coco.parent / "images" / image["file_name"]).read_bytes()
        distance, ref = nearest_reference(dct_fingerprint(data), references)
        if distance <= SIMILAR_THRESHOLD:
            nearest[ref.split("/")[0]] += 1
        else:
            keep.add(image["id"])
    out = {"images": [im for im in coco["images"] if im["id"] in keep],
           "annotations": [a for a in coco["annotations"] if a["image_id"] in keep],
           "categories": coco["categories"]}
    out_path = args.coco.with_name(args.coco.stem + "_nosim.json")
    out_path.write_text(json.dumps(out, ensure_ascii=False), encoding="utf-8")
    print(f"{len(coco['images'])}장 → {len(out['images'])}장 (제외 {len(coco['images']) - len(keep)}, "
          f"가장 가까운 기준: {dict(nearest)})")
    print("저장:", out_path)


if __name__ == "__main__":
    main()
