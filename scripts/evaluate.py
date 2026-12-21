"""팀 검증 목록에 대한 예측 CSV를 읽어 로컬 mAP를 계산한다."""

import argparse
import csv
import json
from collections import defaultdict
from math import isfinite
from pathlib import Path
from statistics import mean


# 기존 09·10번 실험의 평가 함수와 가상 박스 검사를 여기에 포함한다.
IOU_THRESHOLDS = (0.75, 0.80, 0.85, 0.90, 0.95)


def box_iou(first, second):
    x1, y1, x2, y2 = first
    a1, b1, a2, b2 = second
    overlap = max(0, min(x2, a2) - max(x1, a1)) * max(0, min(y2, b2) - max(y1, b1))
    union = (x2 - x1) * (y2 - y1) + (a2 - a1) * (b2 - b1) - overlap
    return overlap / union if union > 0 else 0.0


def evaluate(ground_truth, predictions):
    # 정답: (image_id, category_id, xyxy)
    # 예측: (image_id, category_id, score, xyxy)
    truth_by_class = defaultdict(lambda: defaultdict(list))
    for image_id, category_id, box in ground_truth:
        truth_by_class[category_id][image_id].append(box)
    if not truth_by_class:
        raise ValueError("평가할 정답 박스가 없습니다.")

    predictions_by_class = defaultdict(list)
    for image_id, category_id, score, box in predictions:
        predictions_by_class[category_id].append((image_id, score, box))
    for rows in predictions_by_class.values():
        rows.sort(key=lambda row: row[1], reverse=True)

    map_by_iou = {}
    for threshold in IOU_THRESHOLDS:
        class_aps = []
        for category_id, truth_by_image in truth_by_class.items():
            total_truth = sum(map(len, truth_by_image.values()))
            matched = set()
            tp = 0
            points = []
            for rank, (image_id, _, prediction) in enumerate(
                predictions_by_class[category_id], start=1
            ):
                candidates = (
                    (box_iou(prediction, truth), (image_id, index))
                    for index, truth in enumerate(truth_by_image.get(image_id, []))
                    if (image_id, index) not in matched
                )
                overlap, match = max(candidates, default=(0.0, None), key=lambda item: item[0])
                if match is not None and overlap >= threshold:
                    matched.add(match)
                    tp += 1
                points.append((tp / total_truth, tp / rank))

            ap = mean(
                max((p for r, p in points if r >= recall / 100), default=0.0)
                for recall in range(101)
            )
            class_aps.append(ap)
        map_by_iou[threshold] = mean(class_aps)
    return map_by_iou

def check_metric():
    # 가상 박스의 점수를 계산해 매칭과 평균이 의도대로 동작하는지 확인한다.
    box = (0, 0, 100, 100)
    truth = [(1, 1900, box)]
    perfect = [(1, 1900, 0.9, box)]
    shifted = [(1, 1900, 0.9, (0, 0, 80, 100))]  # IoU 0.80
    wrong_class = [(1, 9999, 0.9, box)]
    wrong_image_first = [(2, 1900, 0.99, box), *perfect]
    assert list(evaluate(truth, perfect).values()) == [1.0] * 5
    assert list(evaluate(truth, shifted).values()) == [1.0, 1.0, 0.0, 0.0, 0.0]
    assert list(evaluate(truth, wrong_class).values()) == [0.0] * 5
    assert list(evaluate(truth, perfect + wrong_class).values()) == [1.0] * 5
    assert list(evaluate(truth, wrong_image_first).values()) == [0.5] * 5

    # 같은 정답에 붙은 두 번째 예측은 중복으로 처리된다.
    two_truth = [(1, 1900, box), (2, 1900, box)]
    duplicate_first = [*perfect, (1, 1900, 0.8, box), (2, 1900, 0.7, box)]
    assert all(0.83 < ap < 0.84 for ap in evaluate(two_truth, duplicate_first).values())
    print("가상 박스 검사 통과")


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def checked_box(values, image):
    # CSV와 COCO는 모두 원본 픽셀의 좌상단 x, y, 너비, 높이 형식이다.
    x, y, w, h = map(float, values)
    if not all(isfinite(v) for v in (x, y, w, h)) or not (
        0 <= x < x + w <= image["width"] + 1e-7
        and 0 <= y < y + h <= image["height"] + 1e-7
    ):
        raise ValueError("박스가 이미지 범위를 벗어나거나 크기가 올바르지 않습니다.")
    return x, y, x + w, y + h


def load_validation(directory):
    if not directory.is_dir():
        raise FileNotFoundError("공통 데이터가 없습니다. python scripts/setup_team.py부터 실행하세요.")
    split = read_json(directory / "train_val_split.json")
    labels = read_json(directory / "validation_annotations.json")
    by_name = {image["file_name"]: image for image in labels["images"]}
    names = split["validation"]
    if len(names) != 44 or len(set(names)) != len(names) or any(name not in by_name for name in names):
        raise ValueError("공통 검증 44장 목록과 정답 라벨이 일치하는지 확인하세요.")

    validation = {by_name[name]["id"]: by_name[name] for name in names}
    categories = {row["id"] for row in labels["categories"]}
    truth = []
    for row in labels["annotations"]:
        image_id, category_id = row["image_id"], row["category_id"]
        if image_id not in validation:
            continue
        if row.get("ignore") or row.get("iscrowd") or category_id not in categories:
            raise ValueError(f"평가용 정답 라벨을 확인하세요. annotation_id={row['id']}")
        truth.append((image_id, category_id, checked_box(row["bbox"], validation[image_id])))
    if len(truth) != 147 or len({category for _, category, _ in truth}) != 30:
        raise ValueError("공통 검증 정답 147개 및 30개 클래스인지 확인하세요.")
    return validation, categories, truth


def load_predictions(path, validation, categories):
    columns = {"image_id", "category_id", "bbox_x", "bbox_y", "bbox_w", "bbox_h", "score"}
    predictions = []
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        headers = reader.fieldnames or []
        if set(headers) - {"annotation_id"} != columns or len(headers) != len(set(headers)):
            raise ValueError("CSV 열을 확인하세요. " + ", ".join(sorted(columns)))
        for row in reader:
            try:
                if None in row or any(row[key] is None for key in columns):
                    raise ValueError("CSV 열 개수를 확인하세요.")
                image_id, category_id = int(row["image_id"]), int(row["category_id"])
                if image_id not in validation:
                    raise ValueError(f"공통 검증 목록에 없는 이미지 ID입니다. {image_id}")
                if category_id not in categories:
                    raise ValueError(f"원래 COCO category_id를 사용하세요. {category_id}")
                score = float(row["score"])
                if not 0 <= score <= 1:
                    raise ValueError("score는 0~1 범위여야 합니다.")
                box = checked_box((row[key] for key in ("bbox_x", "bbox_y", "bbox_w", "bbox_h")),
                                  validation[image_id])
            except (ValueError, TypeError) as error:
                raise ValueError(f"CSV {reader.line_num}번째 줄: {error}") from error
            predictions.append((image_id, category_id, score, box))
    return predictions


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("predictions", type=Path, nargs="?", help="공통 검증 44장에 대한 예측 CSV")
    parser.add_argument("--self-test", action="store_true", help="완벽한 예측, 오분류 등 가상 사례 검사")
    args = parser.parse_args()
    if args.self_test:
        check_metric()
    if args.predictions is None:
        if not args.self_test:
            parser.error("예측 CSV 경로를 입력하세요.")
        return
    validation, categories, truth = load_validation(Path(__file__).resolve().parents[1] / "data/processed/team_baseline")
    predictions = load_predictions(args.predictions, validation, categories)
    scores = evaluate(truth, predictions)
    # 검출이 없는 이미지는 CSV에 행이 없어도 된다. 전체 검증 정답을 계속 채점한다.
    empty = len(validation) - len({image_id for image_id, _, _, _ in predictions})
    print(f"검증 {len(validation)}장 | 정답 박스 {len(truth)}개 | 예측 {len(predictions)}개 | 예측 없는 이미지 {empty}장")
    print(" | ".join(f"mAP@{iou:.2f} {ap:.5f}" for iou, ap in scores.items()))
    print(f"로컬 mAP@[0.75:0.95] {mean(scores.values()):.5f}")


if __name__ == "__main__":
    main()
