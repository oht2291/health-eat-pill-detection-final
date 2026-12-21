"""기존 가중치로 팀 검증 44장만 추론한다."""

import argparse
import csv
from pathlib import Path

from compare import ROOT, load_validation


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("weights", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--images", type=Path, default=ROOT / "data/raw/train_images")
    parser.add_argument("--size", type=int, default=640, choices=[640, 960, 1280])
    parser.add_argument("--conf", type=float, default=0.05)
    parser.add_argument(
        "--single", action="store_true", help="셀 14처럼 이미지별로 호출"
    )
    args = parser.parse_args()
    if not args.weights.is_file() or args.output.exists() or not 0 <= args.conf <= 1:
        parser.error("기존 가중치, 새 출력 경로, 0~1 신뢰도를 확인하세요.")
    images, categories, _ = load_validation(ROOT / "data/processed/team_baseline")
    ids = {Path(info["file_name"]).name: idx for idx, info in images.items()}
    paths = [str(args.images / name) for name in ids]
    if len(paths) != 44 or not all(Path(p).is_file() for p in paths):
        raise ValueError("검증 이미지 누락")

    from ultralytics import YOLO

    model = YOLO(str(args.weights))
    mapping = {idx: int(label.split("-")[1]) for idx, label in model.names.items()}
    if len(mapping) != 56 or set(mapping.values()) != categories:
        raise ValueError("56종 클래스 매핑 불일치")
    rows = []
    for source in paths if args.single else [paths]:
        results = model.predict(
            source=source,
            imgsz=args.size,
            conf=args.conf,
            iou=0.7,
            max_det=4,
            device=0,
            verbose=False,
        )
        for result in results:
            image_id = ids.pop(Path(result.path).name)
            for box in result.boxes:
                x, y, right, bottom = box.xyxy[0].tolist()
                rows.append(
                    [
                        image_id,
                        mapping[int(box.cls.item())],
                        x,
                        y,
                        right - x,
                        bottom - y,
                        float(box.conf.item()),
                    ]
                )
    if ids:
        raise ValueError("검증 추론 일부 누락")
    with args.output.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(
            ["image_id", "category_id", "bbox_x", "bbox_y", "bbox_w", "bbox_h", "score"]
        )
        writer.writerows(rows)


if __name__ == "__main__":
    main()
