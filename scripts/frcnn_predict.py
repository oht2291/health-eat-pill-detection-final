"""Faster R-CNN(H2) 가중치로 사진 폴더를 예측한다 (torch, torchvision, pillow, numpy만 필요).

가중치 폴더(드라이브로 받은 것)에 best.pt, classes.json이 있어야 한다.
전처리: RGB → 0~1 (255로 나눔), 크기 조정은 torchvision 기본(min_size 800, max_size 1333).
클래스 번호 → K-코드: 모델 번호 i+1 = (classes.json의 team + extra)[i], 0은 배경.

사용 예:
    python scripts/frcnn_predict.py --weights-dir H2폴더 --images data/raw/test_images --out pred.json
    python scripts/frcnn_predict.py --weights-dir H2폴더 --images 사진폴더 --out pred.csv   # ensemble_raw/ CSV 형식

출력 JSON: {파일 이름(확장자 제외): [[category_id, score, x1, y1, x2, y2], ...]} score 높은 순
(H2 raw_test.json / raw_val.json 과 같은 조건: score 0.001 이상, 사진당 최대 100개, 클래스 무관 NMS 없음)
"""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torchvision.models import detection
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor

def load_model(weights_dir, device):
    classes = json.loads((weights_dir / "classes.json").read_text(encoding="utf-8"))
    cat_ids = classes["team"] + classes["extra"]          # 모델 번호 i+1 = cat_ids[i] (0은 배경)
    model = detection.fasterrcnn_mobilenet_v3_large_fpn(weights=None, weights_backbone=None)
    in_features = model.roi_heads.box_predictor.cls_score.in_features
    model.roi_heads.box_predictor = FastRCNNPredictor(in_features, len(cat_ids) + 1)
    model.load_state_dict(torch.load(weights_dir / "best.pt", map_location=device))
    model.roi_heads.score_thresh = 0.001
    model.roi_heads.detections_per_img = 100
    return model.to(device).eval(), {i + 1: c for i, c in enumerate(cat_ids)}


@torch.no_grad()
def predict(model, label_to_cat, path, device):
    image = np.array(Image.open(path).convert("RGB"))
    tensor = torch.from_numpy(image).permute(2, 0, 1).float() / 255.0
    out = model([tensor.to(device)])[0]
    h, w = image.shape[:2]
    rows = []
    for (x1, y1, x2, y2), s, l in zip(out["boxes"].tolist(), out["scores"].tolist(), out["labels"].tolist()):
        x1, y1, x2, y2 = max(0.0, x1), max(0.0, y1), min(float(w), x2), min(float(h), y2)
        if x2 - x1 > 0 and y2 - y1 > 0 and l in label_to_cat:
            rows.append([label_to_cat[l], s, x1, y1, x2, y2])
    return rows


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--weights-dir", type=Path, required=True, help="best.pt와 classes.json이 있는 폴더")
    p.add_argument("--images", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--limit", type=int, default=0, help="앞에서 몇 장만 (시험용)")
    args = p.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, label_to_cat = load_model(args.weights_dir, device)
    files = sorted(f for f in args.images.iterdir() if f.suffix.lower() in (".png", ".jpg", ".jpeg"))
    if args.limit:
        files = files[:args.limit]
    preds = {}
    for i, f in enumerate(files, 1):
        preds[f.stem] = predict(model, label_to_cat, f, device)
        if i % 100 == 0:
            print(f"{i}/{len(files)}", flush=True)
    if args.out.suffix == ".csv":
        # ensemble_raw/h2_test_raw.csv와 같은 열 (score 높은 순, 원본 픽셀 좌표)
        with args.out.open("w", newline="", encoding="utf-8") as stream:
            wr = csv.writer(stream)
            wr.writerow(["image_id", "file_name", "category_id", "score", "x1", "y1", "x2", "y2"])
            names = {f.stem: f.name for f in files}
            for k, rows in preds.items():
                for c, sc, x1, y1, x2, y2 in rows:
                    wr.writerow([k, names[k], c, repr(sc), repr(x1), repr(y1), repr(x2), repr(y2)])
    else:
        args.out.write_text(json.dumps(preds), encoding="utf-8")
    print(f"{len(files)}장 → {args.out}")


if __name__ == "__main__":
    main()
