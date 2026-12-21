"""학습된 모델로 외부 데이터(COCO) 라벨을 자동 검사해서, 박스가 어긋난 사진을 걸러낸다.

AI Hub 원본에는 라벨 박스가 실제 알약 위치에서 통째로 어긋난 사진이 섞여 있다.
이런 사진으로 학습하면 박스 위치를 틀리게 배운다 (대회 채점이 IoU 0.75~0.95라 특히 손해).

검사 (사진마다, 클래스는 보지 않고 위치만 본다):
1. 라벨 박스마다 모델 예측(score ≥ 0.3) 중 IoU가 가장 큰 값이 --min-iou(0.8) 이상이어야 한다.
2. 라벨 박스와 겹치지 않는 자리(IoU < 0.3)에 score ≥ 0.5 예측이 있으면 안 된다 (덜 지워진 알약 등).
통과한 사진만 <원래 이름>_qa.json으로 같은 폴더에 저장한다.
56종이 아닌 알약도 라벨로 남긴 데이터(--keep-others)는 1번을 56종 박스에만 적용한다
(검사 모델이 56종만 배웠기 때문). 2번은 모든 라벨 박스와 비교한다.

예시 (저장소 루트):
    python scripts/aihub_qa_filter.py --model B_team_aihub_seed42 --coco data/external/aihub_mixed/annotations.json
"""

import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
from evaluate import box_iou  # noqa: E402
from frcnn_train import DEVICE, OUT_ROOT, build_model, load_classes, predict_file  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", required=True, help="검사에 쓸 모델 실험 폴더 이름")
    parser.add_argument("--coco", type=Path, required=True)
    parser.add_argument("--min-iou", type=float, default=0.8)
    args = parser.parse_args()

    coco = json.loads(args.coco.read_text(encoding="utf-8"))
    num_classes, _, team = load_classes(OUT_ROOT / args.model)
    model = build_model(num_classes, pretrained=False).to(DEVICE)
    model.load_state_dict(torch.load(OUT_ROOT / args.model / "best.pt", map_location=DEVICE))
    model.eval()

    anns, ours = defaultdict(list), defaultdict(list)
    for ann in coco["annotations"]:
        x, y, w, h = ann["bbox"]
        anns[ann["image_id"]].append((x, y, x + w, y + h))
        if ann["category_id"] in team:
            ours[ann["image_id"]].append((x, y, x + w, y + h))

    keep_ids, reasons = set(), Counter()
    bad_examples = []
    for i, image in enumerate(coco["images"], start=1):
        preds = [(s, (x1, y1, x2, y2)) for _, s, x1, y1, x2, y2 in
                 predict_file(model, args.coco.parent / "images" / image["file_name"]) if s >= 0.3]
        truth = anns[image["id"]]
        worst = min((max((box_iou(t, p) for _, p in preds), default=0.0) for t in ours[image["id"]]), default=0.0)
        extra = [s for s, p in preds if s >= 0.5 and all(box_iou(t, p) < 0.3 for t in truth)]
        if worst < args.min_iou:
            reasons["라벨 박스 위치가 어긋남"] += 1
            bad_examples.append((image["file_name"], f"최소 IoU {worst:.2f}"))
        elif extra:
            reasons["라벨 없는 자리에 알약이 보임"] += 1
            bad_examples.append((image["file_name"], f"라벨 밖 예측 score {max(extra):.2f}"))
        else:
            keep_ids.add(image["id"])
        if i % 200 == 0:
            print(f"  검사 {i}/{len(coco['images'])}", flush=True)

    out = {"images": [im for im in coco["images"] if im["id"] in keep_ids],
           "annotations": [a for a in coco["annotations"] if a["image_id"] in keep_ids],
           "categories": coco["categories"]}
    out_path = args.coco.with_name(args.coco.stem + "_qa.json")
    out_path.write_text(json.dumps(out, ensure_ascii=False), encoding="utf-8")
    report = {"checked": len(coco["images"]), "kept": len(out["images"]), "removed": dict(reasons),
              "boxes_kept": len(out["annotations"]),
              "classes_kept": len({a["category_id"] for a in out["annotations"]}),
              "removed_examples": bad_examples[:50]}
    out_path.with_name(args.coco.stem + "_qa_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in report.items() if k != "removed_examples"}, ensure_ascii=False))
    print("저장:", out_path)


if __name__ == "__main__":
    main()
