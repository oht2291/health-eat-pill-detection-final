"""여러 Faster R-CNN 실험의 예측을 WBF(Weighted Boxes Fusion)로 합쳐 제출 파일을 만든다.

각 실험 폴더의 analysis/raw_val.json, raw_test.json(frcnn_analyze.py가 만든 원본 예측)을 읽는다.
같은 클래스이고 IoU가 기준 이상인 박스끼리 묶어서, score로 가중 평균한 좌표 하나로 합친다.
합친 score = 묶인 score 합 / 모델 수 (한 모델만 찾은 박스는 점수가 낮아진다).

예)
  python scripts/frcnn_ensemble.py --runs D_team_aihub_mixed_qa_seed42 D2_team_aihub_mixed250_qa_seed42 --name E_D_D2
"""
import argparse
import json
import sys
from pathlib import Path
from statistics import mean

sys.path.insert(0, str(Path(__file__).resolve().parent))
from evaluate import box_iou, evaluate as team_evaluate, load_validation  # noqa: E402
from frcnn_analyze import write_submission  # noqa: E402
from frcnn_train import OUT_ROOT, TEAM  # noqa: E402


def wbf(model_rows, weights, iou_thr, min_score=0.001):
    """model_rows: 모델별 [c, s, x1, y1, x2, y2] 목록. 반환: 합친 목록(score 높은 순)."""
    boxes = []
    for rows, w in zip(model_rows, weights):
        boxes += [(c, s * w, x1, y1, x2, y2) for c, s, x1, y1, x2, y2 in rows if s >= min_score]
    boxes.sort(key=lambda b: b[1], reverse=True)
    clusters = []  # [class, members, fused_box]
    for box in boxes:
        best, best_iou = None, iou_thr
        for cluster in clusters:
            if cluster[0] != box[0]:
                continue
            iou = box_iou(box[2:], cluster[2])
            if iou >= best_iou:
                best, best_iou = cluster, iou
        if best is None:
            clusters.append([box[0], [box], box[2:]])
        else:
            best[1].append(box)
            total = sum(m[1] for m in best[1])
            best[2] = tuple(sum(m[1] * m[2 + i] for m in best[1]) / total for i in range(4))
    total_weight = sum(weights)
    fused = [[c, min(1.0, sum(m[1] for m in members) / total_weight), *box]
             for c, members, box in clusters]
    fused.sort(key=lambda r: r[1], reverse=True)
    return fused


def fuse_all(raws, weights, iou_thr):
    keys = set().union(*raws)
    return {k: wbf([raw.get(k, []) for raw in raws], weights, iou_thr) for k in keys}


def score(fused_val, truth):
    preds = [(int(k), c, s, (x1, y1, x2, y2)) for k, rows in fused_val.items() for c, s, x1, y1, x2, y2 in rows]
    by_iou = team_evaluate(truth, preds)
    return mean(by_iou.values()), by_iou


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs", nargs="+", required=True, help="data/outputs/frcnn 아래 실험 폴더 이름들")
    parser.add_argument("--weights", nargs="+", type=float, help="모델별 가중치 (기본: 모두 1)")
    parser.add_argument("--iou", type=float, default=0.55, help="같은 알약으로 묶을 IoU 기준")
    parser.add_argument("--name", required=True, help="결과 폴더 이름")
    args = parser.parse_args()
    weights = args.weights or [1.0] * len(args.runs)

    def load(run, split):
        return json.load(open(OUT_ROOT / run / "analysis" / f"{split}.json", encoding="utf-8"))

    _, _, truth = load_validation(TEAM)
    raw_vals = [load(r, "raw_val") for r in args.runs]
    for run, raw in zip(args.runs, raw_vals):
        single = {k: [row for row in rows if row[1] >= 0.001] for k, rows in raw.items()}
        m, by_iou = score(single, truth)
        print(f"[단독] {run}: 검증 mAP {m:.5f} | AP@0.9 {by_iou[0.9]:.4f} AP@0.95 {by_iou[0.95]:.4f}")

    fused_val = fuse_all(raw_vals, weights, args.iou)
    m, by_iou = score(fused_val, truth)
    print(f"[WBF] iou {args.iou}, 가중치 {weights}: 검증 mAP {m:.5f} | AP@0.9 {by_iou[0.9]:.4f} AP@0.95 {by_iou[0.95]:.4f}")

    fused_test = fuse_all([load(r, "raw_test") for r in args.runs], weights, args.iou)
    out = OUT_ROOT / args.name
    out.mkdir(parents=True, exist_ok=True)
    path = out / "submission_wbf.csv"
    rows = write_submission(fused_test, {"score": 0.001, "max_per": None, "nms": None}, path)
    json.dump({"runs": args.runs, "weights": weights, "iou": args.iou, "val_map": round(m, 5),
               "val_ap_by_iou": {str(k): round(v, 5) for k, v in by_iou.items()}, "rows": rows},
              open(out / "result.json", "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    print(f"제출 파일: {path} ({rows}행)")


if __name__ == "__main__":
    main()
