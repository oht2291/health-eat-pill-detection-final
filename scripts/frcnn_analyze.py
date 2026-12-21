"""학습된 Faster R-CNN으로 ① 후처리 조합 비교 ② 오답 분석을 한다 (재학습 없음).

1) 검증 44장과 test 842장을 한 번만 예측해서, 낮은 점수 박스까지 raw_*.json으로 저장한다 (다시 실행하면 재사용).
2) 저장된 예측에 여러 후처리(score 기준, 사진당 개수, 클래스 무관 중복 제거)를 적용해 팀 채점 함수로 비교한다.
3) 기본 후처리 기준으로 검증 정답 박스를 '정답 / 위치 오차 / 종류 혼동 / 놓침'으로 나누고,
   IoU 기준별 점수, 클래스별 AP, 혼동 쌍, test 예측 분포를 정리한다.
4) --make 로 지정한 후처리 조합의 Kaggle 제출 파일을 만든다.

예시 (저장소 루트):
    python scripts/frcnn_analyze.py --name B_team_aihub_seed42
    python scripts/frcnn_analyze.py --name B_team_aihub_seed42 --make "score=0.001,max=4,nms=0.5"

결과: data/outputs/frcnn/<name>/analysis/
    postprocess_grid.csv   후처리 조합별 검증 점수
    errors.csv             검증 정답 박스마다 판정
    report.md              요약
    worst_*.png            점수가 낮은 검증 사진에 정답(초록)·예측(빨강) 박스를 그린 그림
"""

import argparse
import csv
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean

import torch
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
from evaluate import IOU_THRESHOLDS, box_iou, evaluate as team_evaluate, load_validation  # noqa: E402
from frcnn_train import (DEVICE, OUT_ROOT, TEAM, TEST_IMAGES, TRAIN_IMAGES, build_model,  # noqa: E402
                         load_classes, predict_file)


def load_model(out_dir, num_classes):
    # 어떤 모델로 학습했는지는 result.json에 적혀 있다 (없으면 예전 기본 모델)
    result = out_dir / "result.json"
    name = json.loads(result.read_text(encoding="utf-8")).get("model", "") if result.exists() else ""
    arch = "resnet50_v2" if "resnet50" in name else "mobilenet_v3"
    model = build_model(num_classes, pretrained=False, arch=arch).to(DEVICE)
    model.load_state_dict(torch.load(out_dir / "best.pt", map_location=DEVICE))
    model.roi_heads.score_thresh = 0.001   # 낮은 점수 박스까지 받아 둔다 (기본 0.05)
    model.roi_heads.detections_per_img = 100
    return model.eval()


def raw_predictions(model, files, cache, label_to_cat):
    """{사진 키: [(category_id, score, x1, y1, x2, y2), ...]} score 높은 순. cache가 있으면 재사용."""
    if cache.exists():
        return {k: [tuple(r) for r in v] for k, v in json.loads(cache.read_text(encoding="utf-8")).items()}
    out = {}
    for i, (key, path) in enumerate(files, start=1):
        out[key] = [(label_to_cat[label], score, x1, y1, x2, y2)
                    for label, score, x1, y1, x2, y2 in predict_file(model, path)
                    if label in label_to_cat]
        if i % 100 == 0:
            print(f"  예측 {i}/{len(files)}", flush=True)
    cache.write_text(json.dumps(out), encoding="utf-8")
    return out


def agnostic_nms(rows, iou):
    """같은 자리에 겹친 박스는 클래스가 달라도 점수가 가장 높은 것만 남긴다."""
    kept = []
    for row in rows:
        if all(box_iou(row[2:], k[2:]) < iou for k in kept):
            kept.append(row)
    return kept


def postprocess(rows, score=0.05, max_per=4, nms=None):
    """rows는 score 높은 순. 하나도 안 남으면 가장 높은 1개는 남긴다."""
    kept = [r for r in rows if r[1] >= score] or rows[:1]
    if nms:
        kept = agnostic_nms(kept, nms)
    return kept[:max_per] if max_per else kept


def parse_setting(text):
    setting = {"score": 0.05, "max_per": 4, "nms": None}
    for part in text.split(","):
        key, value = part.split("=")
        key = {"max": "max_per"}.get(key.strip(), key.strip())
        setting[key] = None if value.strip().lower() in ("none", "0") else float(value)
    if setting["max_per"]:
        setting["max_per"] = int(setting["max_per"])
    return setting


def label_of(setting):
    nms = setting["nms"] if setting["nms"] else "없음"
    return f"score≥{setting['score']}, 사진당 {setting['max_per'] or '제한없음'}개, 클래스무관 중복제거 {nms}"


def score_val(raw_val, truth, setting):
    preds = [(int(k), c, s, (x1, y1, x2, y2))
             for k, rows in raw_val.items() for c, s, x1, y1, x2, y2 in postprocess(rows, **setting)]
    by_iou = team_evaluate(truth, preds)
    return mean(by_iou.values()), by_iou, preds


def classify_errors(validation, truth, preds):
    """정답 박스마다: 같은 클래스 예측 중 IoU가 가장 큰 것, 다른 클래스 예측 중 IoU가 가장 큰 것을 보고 판정."""
    by_image = defaultdict(list)
    for image_id, c, s, box in preds:
        by_image[image_id].append((c, s, box))
    rows = []
    for image_id, c, box in truth:
        same = max((box_iou(box, b) for pc, _, b in by_image[image_id] if pc == c), default=0.0)
        other = max(((box_iou(box, b), pc, s) for pc, s, b in by_image[image_id] if pc != c), default=(0.0, None, 0))
        if same >= 0.95:
            kind = "정답 (IoU≥0.95)"
        elif same >= 0.75:
            kind = "정답이지만 위치가 조금 어긋남 (0.75≤IoU<0.95)"
        elif same >= 0.5:
            kind = "위치 오차 (0.5≤IoU<0.75)"
        elif other[0] >= 0.5:
            kind = "종류 혼동 (자리는 맞고 클래스가 틀림)"
        else:
            kind = "놓침 (근처에 예측 없음)"
        rows.append({"image_id": image_id, "file_name": validation[image_id]["file_name"], "category_id": c,
                     "same_class_iou": round(same, 3), "kind": kind,
                     "confused_with": other[1] if kind.startswith("종류") else "",
                     "confused_score": round(other[2], 3) if kind.startswith("종류") else ""})
    return rows


def per_class_ap(truth, preds):
    out = {}
    for c in sorted({t[1] for t in truth}):
        t = [x for x in truth if x[1] == c]
        p = [x for x in preds if x[1] == c]
        out[c] = mean(team_evaluate(t, p).values()) if p else 0.0
    return out


def draw_image(path, truth_boxes, pred_rows, out_path):
    image = Image.open(path).convert("RGB")
    draw = ImageDraw.Draw(image)
    for c, box in truth_boxes:
        draw.rectangle(box, outline=(0, 200, 0), width=5)
        draw.text((box[0] + 6, box[1] + 6), f"GT {c}", fill=(0, 200, 0))
    for c, s, box in pred_rows:
        draw.rectangle(box, outline=(230, 0, 0), width=3)
        draw.text((box[0] + 6, box[3] - 18), f"{c} {s:.2f}", fill=(230, 0, 0))
    image.thumbnail((900, 900))
    image.save(out_path)


def write_submission(raw_test, setting, path):
    rows = []
    for key in sorted(raw_test, key=int):
        for c, s, x1, y1, x2, y2 in postprocess(raw_test[key], **setting):
            w, h = int(round(x2 - x1)), int(round(y2 - y1))
            if w > 0 and h > 0:
                rows.append([int(key), c, int(round(x1)), int(round(y1)), w, h, round(s, 4)])
    assert {r[0] for r in rows} == {int(k) for k in raw_test}, "예측이 없는 test 사진이 있습니다"
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["annotation_id", "image_id", "category_id", "bbox_x", "bbox_y", "bbox_w", "bbox_h", "score"])
        for index, row in enumerate(rows, start=1):
            writer.writerow([index] + row)
    return len(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--name", required=True, help="data/outputs/frcnn/ 아래 실험 폴더 이름")
    parser.add_argument("--make", action="append", default=[],
                        help='제출 파일을 만들 후처리, 예: "score=0.001,max=4,nms=0.5" (여러 번 가능)')
    args = parser.parse_args()

    out_dir = OUT_ROOT / args.name
    ana = out_dir / "analysis"
    ana.mkdir(exist_ok=True)
    categories = json.loads((TEAM / "train_annotations.json").read_text(encoding="utf-8"))["categories"]
    cat_ids = sorted(c["id"] for c in categories)
    names = {c["id"]: c.get("name", "") for c in categories}
    num_classes, label_to_cat, team = load_classes(out_dir)
    validation, _, truth = load_validation(TEAM)

    need_model = not ((ana / "raw_val.json").exists() and (ana / "raw_test.json").exists())
    model = load_model(out_dir, num_classes) if need_model else None
    print("검증 44장 예측", flush=True)
    raw_val = raw_predictions(model, [(str(i), TRAIN_IMAGES / v["file_name"]) for i, v in validation.items()],
                              ana / "raw_val.json", label_to_cat)
    print("test 842장 예측", flush=True)
    test_files = sorted(TEST_IMAGES.glob("*.png"), key=lambda p: int(p.stem))
    raw_test = raw_predictions(model, [(p.stem, p) for p in test_files], ana / "raw_test.json", label_to_cat)

    # ── 1) 후처리 조합 비교 ──
    grid = []
    for score in (0.001, 0.01, 0.05, 0.3, 0.5):
        for max_per in (4, 6, 10, None):
            for nms in (None, 0.7, 0.5):
                setting = {"score": score, "max_per": max_per, "nms": nms}
                m, by_iou, _ = score_val(raw_val, truth, setting)
                grid.append({"score": score, "max_per": max_per or "제한없음", "nms": nms or "없음",
                             "mAP": round(m, 5), **{f"AP@{t}": round(v, 4) for t, v in by_iou.items()}})
    grid.sort(key=lambda r: -r["mAP"])
    with (ana / "postprocess_grid.csv").open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(grid[0]))
        writer.writeheader()
        writer.writerows(grid)

    # ── 2) 오답 분석 (현재 제출과 같은 기본 후처리) ──
    base = {"score": 0.05, "max_per": 4, "nms": None}
    base_map, base_iou, base_preds = score_val(raw_val, truth, base)
    errors = classify_errors(validation, truth, base_preds)
    with (ana / "errors.csv").open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(errors[0]))
        writer.writeheader()
        writer.writerows(errors)
    kinds = Counter(e["kind"] for e in errors)
    ious = sorted(e["same_class_iou"] for e in errors if e["same_class_iou"] >= 0.5)
    class_ap = per_class_ap(truth, base_preds)
    confusions = Counter((e["category_id"], e["confused_with"]) for e in errors if e["confused_with"] != "")

    # 사진별 점수 → 가장 낮은 사진 그림으로 저장
    image_scores = []
    for image_id in validation:
        t = [x for x in truth if x[0] == image_id]
        p = [x for x in base_preds if x[0] == image_id]
        image_scores.append((mean(team_evaluate(t, p).values()), image_id))
    image_scores.sort()
    for old in ana.glob("worst_*.png"):
        old.unlink()
    for rank, (s, image_id) in enumerate(image_scores[:6], start=1):
        draw_image(TRAIN_IMAGES / validation[image_id]["file_name"],
                   [(c, b) for i, c, b in truth if i == image_id],
                   [(c, sc, b) for i, c, sc, b in base_preds if i == image_id],
                   ana / f"worst_{rank}_img{image_id}_{s:.2f}.png")

    # ── 3) test 예측 분포 ──
    test_base = {k: postprocess(v, **base) for k, v in raw_test.items()}
    confident = Counter(sum(1 for r in v if r[1] >= 0.5) for v in raw_test.values())
    pred_classes = Counter(r[0] for v in test_base.values() for r in v)
    val_classes = {t[1] for t in truth}
    low_max = sum(1 for v in raw_test.values() if not v or v[0][1] < 0.5)
    dup_images = sum(1 for v in test_base.values() if len(agnostic_nms(v, 0.5)) < len(v))
    dup_val = sum(1 for k, v in raw_val.items() if len(agnostic_nms(postprocess(v, **base), 0.5))
                  < len(postprocess(v, **base)))

    # ── 4) 보고서 ──
    lines = [f"# {args.name} 후처리·오답 분석", "",
             f"기본 후처리({label_of(base)}) 검증 mAP@[0.75:0.95] = **{base_map:.5f}**", "",
             "## IoU 기준별 점수", "", "| IoU | " + " | ".join(str(t) for t in IOU_THRESHOLDS) + " |",
             "|---|" + "---|" * len(IOU_THRESHOLDS),
             "| AP | " + " | ".join(f"{base_iou[t]:.4f}" for t in IOU_THRESHOLDS) + " |", "",
             "## 후처리 조합 상위 10개 (검증 44장)", "", "| score | 사진당 | 중복제거 | mAP | AP@0.95 |", "|---|---|---|---|---|"]
    lines += [f"| {r['score']} | {r['max_per']} | {r['nms']} | {r['mAP']:.5f} | {r['AP@0.95']:.4f} |" for r in grid[:10]]
    lines += ["", f"전체 {len(grid)}개 조합: postprocess_grid.csv", "",
              f"## 검증 정답 박스 {len(errors)}개 판정", "", "| 판정 | 개수 |", "|---|---|"]
    lines += [f"| {k} | {v} |" for k, v in kinds.most_common()]
    if ious:
        q = lambda f: ious[min(len(ious) - 1, int(len(ious) * f))]  # noqa: E731
        lines += ["", f"같은 클래스 박스와의 IoU (≥0.5인 {len(ious)}개): 하위10% {q(0.1):.3f} · 중앙값 {q(0.5):.3f} · "
                  f"상위10% {q(0.9):.3f}"]
    lines += ["", "## 혼동 쌍 (정답 → 예측)", ""]
    lines += [f"- {a} {names.get(a, '')} → {b} {names.get(b, '')}: {n}건" for (a, b), n in confusions.most_common()] or ["- 없음"]
    lines += ["", "## AP가 낮은 클래스 (검증에 있는 30종 중 하위 8개)", "", "| 클래스 | 이름 | AP |", "|---|---|---|"]
    lines += [f"| {c} | {names.get(c, '')} | {ap:.3f} |" for c, ap in sorted(class_ap.items(), key=lambda x: x[1])[:8]]
    lines += ["", "## 점수가 낮은 검증 사진", ""]
    lines += [f"- image_id {i} ({validation[i]['file_name']}): {s:.3f}" for s, i in image_scores[:6]]
    lines += ["", "## test 842장 예측 분포", "",
              f"- 점수 0.5 이상 박스 개수별 사진 수: {dict(sorted(confident.items()))}",
              f"- 가장 높은 점수가 0.5 미만인 사진: {low_max}장",
              f"- 기본 후처리 후 같은 자리(IoU≥0.5)에 다른 클래스 박스가 겹친 사진: test {dup_images}장 / 검증 {dup_val}장",
              f"- 예측된 클래스 수: {len(pred_classes)}종 / 56종 (검증에 없는 종 {len(set(pred_classes) - val_classes)}종 포함)",
              f"- 한 번도 예측되지 않은 클래스: {sorted(set(cat_ids) - set(pred_classes))}"]

    made = []
    for text in args.make:
        setting = parse_setting(text)
        tag = f"score{setting['score']}_max{setting['max_per'] or 'all'}_nms{setting['nms'] or 'none'}"
        path = out_dir / f"submission_{tag}.csv"
        n = write_submission(raw_test, setting, path)
        m, _, _ = score_val(raw_val, truth, setting)
        made.append(f"- {path.name}: {label_of(setting)} → 검증 {m:.5f}, {n}행")
        if len(label_to_cat) > len(team):   # 비교용: 56종 예측만 남긴 파일도 만든다
            only56 = {k: [r for r in rows if r[0] in team] for k, rows in raw_test.items()}
            path56 = out_dir / f"submission_{tag}_only56.csv"
            try:
                made.append(f"- {path56.name}: 위와 같고 56종 예측만 → {write_submission(only56, setting, path56)}행")
            except AssertionError:
                made.append(f"- {path56.name}: 56종 예측이 하나도 없는 사진이 있어 만들지 않음")
        extra_rows = sum(1 for rows in raw_test.values() for r in rows if r[0] not in team)
        if extra_rows:
            made.append(f"  (추가 클래스 예측 {extra_rows}개 포함)")
    if made:
        lines += ["", "## 만든 제출 파일", ""] + made

    (ana / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
