"""다른 모델의 제출 CSV와 Faster R-CNN 실험의 test 예측을 WBF로 합친다.

다른 모델(예: YOLO)은 제출 CSV만 있으면 된다. 검증 예측이 없으므로 로컬 채점은 하지 않고
Kaggle 점수로 확인한다. Faster R-CNN 실험은 frcnn_analyze.py를 먼저 실행해 analysis/raw_test.json이 있어야 한다.

사용 예 (YOLO11s 0.99919 + H2 → Kaggle 0.99948):
    python scripts/ensemble_csv_frcnn.py --csv submission_yolo11s.csv --run H2_team_aihub_all \
        --weights 2 1 --name YH_yolo_h2_wbf

Faster R-CNN 실험을 여러 개 합칠 수도 있다 (가중치는 CSV 모델 1개 + 실험 수만큼):
    python scripts/ensemble_csv_frcnn.py --csv submission_yolo11s.csv \
        --run H2_team_aihub_all H1_team_aihub_all_nosim --weights 2 0.5 0.5 --name YHH_yolo_h2_h1_wbf
"""
import argparse
import csv
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from frcnn_analyze import write_submission  # noqa: E402
from frcnn_ensemble import fuse_all  # noqa: E402
from frcnn_train import OUT_ROOT  # noqa: E402


def load_csv(path):
    """제출 CSV → {image_id: [[category_id, score, x1, y1, x2, y2], ...]} score 높은 순."""
    out = {}
    with open(path, encoding="utf-8") as stream:
        for row in csv.DictReader(stream):
            x, y, w, h = (float(row[k]) for k in ("bbox_x", "bbox_y", "bbox_w", "bbox_h"))
            out.setdefault(row["image_id"], []).append(
                [int(row["category_id"]), float(row["score"]), x, y, x + w, y + h])
    for rows in out.values():
        rows.sort(key=lambda r: r[1], reverse=True)
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", type=Path, required=True, help="다른 모델의 제출 CSV")
    parser.add_argument("--run", nargs="+", required=True,
                        help="data/outputs/frcnn 아래 Faster R-CNN 실험 폴더 이름 (여러 개 가능)")
    parser.add_argument("--weights", nargs="+", type=float, default=[2.0, 1.0],
                        help="CSV 모델, Faster R-CNN 실험(들) 순서의 가중치")
    parser.add_argument("--iou", type=float, default=0.55, help="같은 알약으로 묶을 IoU 기준")
    parser.add_argument("--name", required=True, help="결과 폴더 이름")
    args = parser.parse_args()

    assert len(args.weights) == 1 + len(args.run), "가중치 개수 = 1(CSV) + --run 개수 여야 합니다"
    other = load_csv(args.csv)
    frcnns = [json.load(open(OUT_ROOT / run / "analysis" / "raw_test.json", encoding="utf-8")) for run in args.run]
    for run, frcnn in zip(args.run, frcnns):
        assert set(other) == set(frcnn), f"{run}의 test 사진 목록이 CSV와 다릅니다"

    fused = fuse_all([other, *frcnns], args.weights, args.iou)
    out = OUT_ROOT / args.name
    out.mkdir(parents=True, exist_ok=True)
    path = out / f"submission_wbf_{'_'.join(f'{w:g}' for w in args.weights)}.csv"
    rows = write_submission(fused, {"score": 0.001, "max_per": None, "nms": None}, path)
    json.dump({"csv": args.csv.name, "run": args.run if len(args.run) > 1 else args.run[0], "weights": args.weights, "iou": args.iou, "rows": rows},
              open(out / "result.json", "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    print(f"제출 파일: {path} ({rows}행)")


if __name__ == "__main__":
    main()
