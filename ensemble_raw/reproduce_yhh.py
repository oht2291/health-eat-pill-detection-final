"""ensemble_raw/의 CSV 3개로 Kaggle 0.99957 제출 파일(팀 제출 41번, YHH: YOLO11s + Faster R-CNN H2 + H1, WBF 2:0.5:0.5)을 다시 만든다.

다른 파일 없이 혼자 돌아간다 (표준 라이브러리만 사용). WBF·반올림은 reproduce_yh.py와 같다.
    python ensemble_raw/reproduce_yhh.py --out submission_yhh.csv
"""
import argparse
import csv
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))  # 같은 폴더의 reproduce_yh.py
from reproduce_yh import HERE, load, wbf  # noqa: E402


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--yolo", type=Path, default=HERE / "yolo_test_used.csv")
    p.add_argument("--h2", type=Path, default=HERE / "h2_test_raw.csv")
    p.add_argument("--h1", type=Path, default=HERE / "h1_test_raw.csv")
    p.add_argument("--weights", nargs=3, type=float, default=[2.0, 0.5, 0.5], help="YOLO, H2, H1")
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    yolo, h2, h1 = load(args.yolo), load(args.h2), load(args.h1)
    assert set(yolo) == set(h2) == set(h1)
    rows = []
    for key in sorted(yolo, key=int):
        # WBF 뒤 처리: score >= 0.001만 (사실상 그대로), 사진당 개수 제한 없음, NMS 없음
        kept = [r for r in wbf([yolo[key], h2[key], h1[key]], args.weights) if r[1] >= 0.001]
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
