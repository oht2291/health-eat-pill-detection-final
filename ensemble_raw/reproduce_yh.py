"""ensemble_raw/의 CSV 2개로 Kaggle 0.99948 제출 파일(YH: YOLO11s + Faster R-CNN H2, WBF 2:1)을 다시 만든다.

다른 파일 없이 혼자 돌아간다 (표준 라이브러리만 사용).
    python ensemble_raw/reproduce_yh.py --out submission_yh.csv
WBF는 ensemble_boxes 라이브러리가 아니라 scripts/frcnn_ensemble.py의 wbf()와 같은 직접 구현이다.
"""
import argparse
import csv
from pathlib import Path

HERE = Path(__file__).resolve().parent


def load(path):
    """CSV → {image_id: [[category_id, score, x1, y1, x2, y2], ...]} score 높은 순."""
    out = {}
    with open(path, encoding="utf-8") as stream:
        for r in csv.DictReader(stream):
            out.setdefault(r["image_id"], []).append(
                [int(r["category_id"]), float(r["score"]), *(float(r[k]) for k in ("x1", "y1", "x2", "y2"))])
    for rows in out.values():
        rows.sort(key=lambda r: r[1], reverse=True)
    return out


def box_iou(a, b):
    iw = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    ih = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = iw * ih
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def wbf(model_rows, weights, iou_thr=0.55, skip_box_thr=0.001):
    # 1) score < skip_box_thr 버림, score에 모델 가중치를 곱한 뒤 전 모델 박스를 점수 높은 순으로 줄 세움
    boxes = []
    for rows, w in zip(model_rows, weights):
        boxes += [(c, s * w, x1, y1, x2, y2) for c, s, x1, y1, x2, y2 in rows if s >= skip_box_thr]
    boxes.sort(key=lambda b: b[1], reverse=True)
    # 2) 같은 클래스 묶음 중 "현재 합쳐진 박스"와 IoU가 가장 큰 곳(>= iou_thr)에 넣음. 없으면 새 묶음
    clusters = []
    for box in boxes:
        best, best_iou = None, iou_thr
        for cl in clusters:
            if cl[0] != box[0]:
                continue
            iou = box_iou(box[2:], cl[2])
            if iou >= best_iou:
                best, best_iou = cl, iou
        if best is None:
            clusters.append([box[0], [box], box[2:]])
        else:
            best[1].append(box)
            total = sum(m[1] for m in best[1])
            # 좌표 = (가중 score) 가중 평균
            best[2] = tuple(sum(m[1] * m[2 + i] for m in best[1]) / total for i in range(4))
    # 3) 합친 score = 묶음 안 (score x 가중치) 합 / 가중치 총합, 최대 1
    total_weight = sum(weights)
    fused = [[c, min(1.0, sum(m[1] for m in members) / total_weight), *box] for c, members, box in clusters]
    fused.sort(key=lambda r: r[1], reverse=True)
    return fused


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--yolo", type=Path, default=HERE / "yolo_test_used.csv")
    p.add_argument("--h2", type=Path, default=HERE / "h2_test_raw.csv")
    p.add_argument("--weights", nargs=2, type=float, default=[2.0, 1.0], help="YOLO, H2")
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    yolo, h2 = load(args.yolo), load(args.h2)
    assert set(yolo) == set(h2)
    rows = []
    for key in sorted(yolo, key=int):
        # WBF 뒤 처리: score >= 0.001만 (사실상 그대로), 사진당 개수 제한 없음, NMS 없음
        kept = [r for r in wbf([yolo[key], h2[key]], args.weights) if r[1] >= 0.001]
        for c, s, x1, y1, x2, y2 in kept:
            # 좌표는 정수로 반올림 (x, y, w, h 각각), score는 소수 4자리. w나 h가 0이면 버림
            w, h = int(round(x2 - x1)), int(round(y2 - y1))
            if w > 0 and h > 0:
                rows.append([int(key), c, int(round(x1)), int(round(y1)), w, h, round(s, 4)])
    with args.out.open("w", newline="", encoding="utf-8") as stream:
        wr = csv.writer(stream)
        wr.writerow(["annotation_id", "image_id", "category_id", "bbox_x", "bbox_y", "bbox_w", "bbox_h", "score"])
        for i, r in enumerate(rows, 1):
            wr.writerow([i] + r)
    print(f"{len(rows)}행 → {args.out}")


if __name__ == "__main__":
    main()
