"""저장된 예측만 팀 평가기로 채점한다. 노트북 코드는 실행하지 않는다."""

import argparse
import csv
import json
import re
import shutil
import sys
from collections import Counter
from pathlib import Path
from statistics import mean
from tempfile import TemporaryDirectory
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from scripts.evaluate import box_iou, evaluate, load_predictions, load_validation

BASE = "with_vs1_epoch49_ft"
BLUR = "with_vs1_ts1_blur200_epoch49_ft"


def conditions():
    # 셀 번호는 빈 셀을 포함해 0부터 센다.
    yield BASE, 10, "best", 640, "0.05", 14
    for epoch, cell in [(10, 79), (30, 81), (40, 84)]:
        for size in [640, 960, 1280] if epoch == 30 else [640]:
            for weight in ("best", "last"):
                yield BLUR, epoch, weight, size, "0.05", cell if size == 640 else 82
    for weight in ("best", "last"):
        yield BASE, 30, weight, 640, "0.05", 86
    for conf in ("0.01", "0.03", "0.1", "0.15", "0.2", "0.3"):
        yield BASE, 30, "best", 640, conf, 87


def errors(truth, predictions):
    counts = Counter()
    for image, category, box in truth:
        candidates = (
            (box_iou(box, other), score, label)
            for idx, label, score, other in predictions
            if idx == image
        )
        overlap, _, label = max(
            candidates, key=lambda row: row[:2], default=(0, 0, None)
        )
        if overlap < 0.75:
            counts["low_iou_or_missing"] += 1
        else:
            counts["correct" if category == label else "wrong_class"] += 1
    return counts


def compare(folder):
    images, categories, truth = load_validation(folder)
    cells = json.loads((folder / "pill_error_analysis.ipynb").read_text("utf-8"))[
        "cells"
    ]

    def output(index):
        return "".join("".join(o.get("text", [])) for o in cells[index]["outputs"])

    rows = []
    for prefix, epoch, weight, size, conf, cell in conditions():
        run = folder / f"{prefix}{epoch}"
        if epoch == 10:
            tag = "compare" if prefix == BASE else weight
            path = run / f"val_{tag}_conf005_iou070_max4.csv"
        else:
            path = run / f"val_{weight}_img{size}_conf{conf}_iou0.7_max4.csv"
        pred = load_predictions(path, images, categories)
        scores = evaluate(truth, pred)
        strict = f"{mean(scores.values()):.5f}"
        ap95 = f"{scores[0.95]:.5f}"
        if cell == 14:
            tally = errors(truth, pred)
            labels = {
                "correct": "위치·품목 일치",
                "wrong_class": "위치 일치·품목 다름",
                "low_iou_or_missing": "IoU 0.75 미달 또는 예측 없음",
            }
            for key, label in labels.items():
                if not re.search(rf"{re.escape(label)}\s+{tally[key]}\b", output(35)):
                    raise ValueError(f"셀 35 오류 집계 불일치 {key}")
            if f"VS_1 274장 | 팀 mAP {strict} | mAP@0.95 {ap95}" not in output(cell):
                raise ValueError("VS_1 기준 결과 불일치")
        else:
            block = output(cell)
            if cell == 87:
                block = block.split(f"Confidence: {conf}\n")[1].split("Confidence:")[0]
            if cell == 82:
                block = block.split(f"{weight}.pt | imgsz={size}")[1]
            block = block.split(f"=== {weight}.pt 평가 ===")[1].split("===")[0]
            expected = [f"예측 박스 수: {len(pred)}\n", f"mAP@[0.75:0.95] {strict}"]
            expected += [f"mAP@{key:.2f} {value:.5f}" for key, value in scores.items()]
            if not all(item in block for item in expected):
                raise ValueError(f"저장 출력과 불일치: {path.name}")
        rows.append(
            [
                "VS1" if prefix == BASE else "VS1+TS1_blur",
                274 if prefix == BASE else 474,
                epoch,
                weight,
                size,
                conf,
                len(pred),
                strict,
                ap95,
                "csv",
                cell,
            ]
        )

    match = re.search(
        r"VS_1\+TS_1 315장 \| 팀 mAP ([\d.]+) \| mAP@0.95 ([\d.]+)", output(14)
    )
    if not match:
        raise ValueError("315장 결과 누락")
    rows.insert(
        1,
        ["VS1+TS1", 315, 10, "best", 640, "0.05", "", *match.groups(), "notebook", 14],
    )
    return rows, tally


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    with TemporaryDirectory() as tmp, ZipFile(args.archive) as archive:
        folder = Path(tmp)
        shutil.copyfile(
            ROOT / "config/train_val_split.json", folder / "train_val_split.json"
        )
        for entry in archive.infolist():
            name = entry.filename.replace(chr(92), "/")
            if name not in (
                "pill_error_analysis.ipynb",
                "validation_annotations.json",
            ) and not re.fullmatch(r"with_vs1\w+/val_\w[\w.]*\.csv", name):
                continue
            path = folder / name
            path.parent.mkdir(exist_ok=True)
            with path.open("xb") as stream:
                stream.write(archive.read(entry))
        rows, tally = compare(folder)
    args.destination.mkdir(parents=True, exist_ok=False)
    with (args.destination / "comparison.csv").open(
        "w", newline="", encoding="utf-8"
    ) as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(
            [
                "dataset",
                "train_images",
                "epochs",
                "checkpoint",
                "imgsz",
                "conf",
                "boxes",
                "strict_map",
                "map95",
                "source",
                "cell",
            ]
        )
        writer.writerows(rows)
    with (args.destination / "errors.csv").open(
        "w", newline="", encoding="utf-8"
    ) as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(["correct", "wrong_class", "low_iou_or_missing"])
        writer.writerow(
            [tally[k] for k in ("correct", "wrong_class", "low_iou_or_missing")]
        )


if __name__ == "__main__":
    main()
