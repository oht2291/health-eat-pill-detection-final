"""Faster R-CNN(MobileNetV3) 학습 → 팀 공통 검증 채점 → Kaggle 제출 CSV까지 한 번에 실행한다.

팀 공통 데이터(setup_team.py 결과)로 학습하고, --extra로 외부 데이터(COCO json)를 더할 수 있다.
가장 좋은 epoch는 scripts/evaluate.py와 같은 채점 함수(mAP@[0.75:0.95], 검증 44장)로 고른다.

예시 (저장소 루트):
    # A: 팀 데이터만
    python scripts/frcnn_train.py --name A_team_only
    # B: 팀 데이터 + AI Hub 깨끗한 사진 310장
    python scripts/frcnn_train.py --name B_team_aihub --extra data/external/aihub_clean/annotations.json
    # D: + 섞인 사진(56종이 아닌 알약을 지운 것). 둘 다 aihub_qa_filter.py로 라벨 위치를 검사한 파일
    python scripts/frcnn_train.py --name D_team_aihub_mixed --extra data/external/aihub_clean/annotations_qa.json \
        --extra data/external/aihub_mixed/annotations_qa.json
    전체 순서는 docs/frcnn-aihub.md 참고. 장치는 NVIDIA GPU(cuda) → Mac GPU(mps) → CPU 순으로 자동 선택.

결과: data/outputs/frcnn/<name>/
    best.pt                      가장 좋은 epoch의 가중치
    history.csv                  epoch별 손실과 검증 점수
    val_predictions.csv          검증 44장 예측 (score ≥ 0.05, 사진당 최대 100개) → evaluate.py 입력 형식
    val_predictions_filter.csv   제출과 같은 필터(사진당 최대 4개)를 적용한 검증 예측
    submission.csv               Kaggle 제출 파일 (test 842장, 사진당 최대 4개)
    result.json                  설정과 최종 점수
data/outputs/frcnn/experiments.csv 에 실험마다 한 줄씩 쌓인다.
"""

import argparse
import csv
import json
import random
import sys
import time
from pathlib import Path
from statistics import mean

import albumentations as A
import numpy as np
import torch
from albumentations.pytorch import ToTensorV2
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
from evaluate import evaluate as team_evaluate, load_validation  # noqa: E402  팀 공통 채점 함수

TEAM = ROOT / "data/processed/team_baseline"
TRAIN_IMAGES = ROOT / "data/raw/train_images"
TEST_IMAGES = ROOT / "data/raw/test_images"
OUT_ROOT = ROOT / "data/outputs/frcnn"
if torch.cuda.is_available():            # Windows/Linux + NVIDIA GPU
    DEVICE = torch.device("cuda")
elif torch.backends.mps.is_available():   # Mac M1/M2 (Apple GPU)
    DEVICE = torch.device("mps")
else:
    DEVICE = torch.device("cpu")


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


class CocoDataset(torch.utils.data.Dataset):
    """COCO json → (이미지 텐서 0~1, {'boxes': xyxy, 'labels': 1~56})."""

    def __init__(self, coco_json, image_dir, transform, cat_to_label):
        coco = json.loads(Path(coco_json).read_text(encoding="utf-8"))
        self.images, self.image_dir = coco["images"], Path(image_dir)
        self.transform, self.cat_to_label = transform, cat_to_label
        self.anns = {image["id"]: [] for image in self.images}
        for ann in coco["annotations"]:
            self.anns[ann["image_id"]].append(ann)

    def __len__(self):
        return len(self.images)

    def __getitem__(self, index):
        info = self.images[index]
        image = np.array(Image.open(self.image_dir / info["file_name"]).convert("RGB"))
        height, width = image.shape[:2]
        boxes, labels = [], []
        for ann in self.anns[info["id"]]:
            x, y, w, h = ann["bbox"]
            x1, y1, x2, y2 = max(0, x), max(0, y), min(width, x + w), min(height, y + h)
            if x2 - x1 >= 1 and y2 - y1 >= 1:
                boxes.append([x1, y1, x2, y2])
                labels.append(self.cat_to_label[ann["category_id"]])
        out = self.transform(image=image, bboxes=boxes, labels=labels)
        target = {"boxes": torch.tensor(out["bboxes"], dtype=torch.float32).reshape(-1, 4),
                  "labels": torch.tensor(out["labels"], dtype=torch.int64)}
        return out["image"].float() / 255.0, target


def collate(batch):
    return tuple(zip(*batch))


MODELS = {
    # 이름: (만드는 함수, 미리 학습된 가중치)
    "mobilenet_v3": ("fasterrcnn_mobilenet_v3_large_fpn", "FasterRCNN_MobileNet_V3_Large_FPN_Weights"),
    "resnet50_v2": ("fasterrcnn_resnet50_fpn_v2", "FasterRCNN_ResNet50_FPN_V2_Weights"),  # 더 큰 모델 (느리지만 박스가 더 정확)
}


def build_model(num_classes, pretrained=True, arch="mobilenet_v3"):
    from torchvision.models import detection
    from torchvision.models.detection.faster_rcnn import FastRCNNPredictor

    fn_name, weights_name = MODELS[arch]
    fn = getattr(detection, fn_name)
    if pretrained:
        model = fn(weights=getattr(detection, weights_name).DEFAULT, progress=False)
    else:
        model = fn(weights=None, weights_backbone=None)
    in_features = model.roi_heads.box_predictor.cls_score.in_features
    model.roi_heads.box_predictor = FastRCNNPredictor(in_features, num_classes)
    return model


@torch.no_grad()
def predict_file(model, path):
    """사진 한 장 예측 → [(category 번호 1~56, score, x1, y1, x2, y2)], score 높은 순."""
    image = np.array(Image.open(path).convert("RGB"))
    tensor = torch.from_numpy(image).permute(2, 0, 1).float() / 255.0
    out = model([tensor.to(DEVICE)])[0]
    height, width = image.shape[:2]
    rows = []
    for (x1, y1, x2, y2), score, label in zip(out["boxes"].tolist(), out["scores"].tolist(), out["labels"].tolist()):
        x1, y1, x2, y2 = max(0.0, x1), max(0.0, y1), min(float(width), x2), min(float(height), y2)
        if x2 - x1 > 0 and y2 - y1 > 0:
            rows.append((label, score, x1, y1, x2, y2))
    return rows


def ours_only(rows, label_to_cat):
    """label_to_cat에 없는 클래스 예측은 버린다 (지금은 모든 클래스가 들어 있어 아무것도 버리지 않는다)."""
    return [r for r in rows if r[0] in label_to_cat]


def load_classes(out_dir):
    """실험 폴더의 classes.json → (모델 클래스 수, 전체 label→category, 팀 56종 category 집합).
    없으면 56종만 쓴 예전 실험. test에는 56종이 아닌 알약도 있어서(이슈 #31) 추가 클래스 예측도 제출한다."""
    path = Path(out_dir) / "classes.json"
    if path.exists():
        data = json.loads(path.read_text(encoding="utf-8"))
        team, extra = data["team"], data["extra"]
    else:
        team = sorted(c["id"] for c in json.loads((TEAM / "train_annotations.json").read_text(
            encoding="utf-8"))["categories"])
        extra = []
    return len(team) + len(extra) + 1, {i + 1: cat for i, cat in enumerate(team + extra)}, set(team)


def submission_filter(rows, max_per_image=4, score_min=0.05):
    """제출용 필터: score ≥ 0.05, 사진당 최대 4개, 하나도 없으면 가장 높은 1개는 남긴다."""
    kept = [r for r in rows if r[1] >= score_min] or rows[:1]
    return kept[:max_per_image]


def validation_score(model, validation, truth, label_to_cat, max_per_image=None):
    model.eval()
    predictions = []
    for image_id, info in validation.items():
        rows = ours_only(predict_file(model, TRAIN_IMAGES / info["file_name"]), label_to_cat)
        if max_per_image:
            rows = submission_filter(rows, max_per_image)
        predictions += [(image_id, label_to_cat[label], score, (x1, y1, x2, y2))
                        for label, score, x1, y1, x2, y2 in rows]
    return mean(team_evaluate(truth, predictions).values()), predictions


def write_val_csv(path, predictions):
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["image_id", "category_id", "bbox_x", "bbox_y", "bbox_w", "bbox_h", "score"])
        for image_id, category_id, score, (x1, y1, x2, y2) in predictions:
            writer.writerow([image_id, category_id, round(x1, 2), round(y1, 2),
                             round(x2 - x1, 2), round(y2 - y1, 2), round(score, 5)])


def write_submission(model, path, label_to_cat):
    model.eval()
    test_files = sorted(TEST_IMAGES.glob("*.png"), key=lambda p: int(p.stem))
    rows = []
    for file in test_files:
        for label, score, x1, y1, x2, y2 in submission_filter(ours_only(predict_file(model, file), label_to_cat)):
            w, h = int(round(x2 - x1)), int(round(y2 - y1))
            if w > 0 and h > 0:
                rows.append([int(file.stem), label_to_cat[label], int(round(x1)), int(round(y1)), w, h, round(score, 4)])
    assert {r[0] for r in rows} == {int(p.stem) for p in test_files}, "예측이 없는 test 사진이 있습니다"
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["annotation_id", "image_id", "category_id", "bbox_x", "bbox_y", "bbox_w", "bbox_h", "score"])
        for index, row in enumerate(rows, start=1):
            writer.writerow([index] + row)
    return len(test_files), len(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--name", required=True, help="실험 이름 (결과 폴더 이름)")
    parser.add_argument("--extra", type=Path, action="append", default=[],
                        help="추가 학습 데이터 COCO json (이미지는 같은 폴더의 images/). 여러 번 쓸 수 있음")
    parser.add_argument("--epochs", type=int, default=25)
    parser.add_argument("--batch", type=int, default=4)
    parser.add_argument("--lr", type=float, default=0.01)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--note", default="", help="실험 기록에 남길 메모")
    parser.add_argument("--model", choices=list(MODELS), default="mobilenet_v3",
                        help="mobilenet_v3 (기본, 빠름) 또는 resnet50_v2 (큰 모델)")
    parser.add_argument("--max-iters", type=int, default=0, help="속도 시험용: 이 횟수만 학습하고 멈춤 (0=끝까지)")
    args = parser.parse_args()

    out_dir = OUT_ROOT / args.name
    out_dir.mkdir(parents=True, exist_ok=True)
    set_seed(args.seed)

    team_train = TEAM / "train_annotations.json"
    categories = json.loads(team_train.read_text(encoding="utf-8"))["categories"]
    team_ids = sorted(c["id"] for c in categories)
    # --extra COCO에 56종이 아닌 알약 클래스가 있으면(--keep-others로 만든 데이터) 뒤에 이어 붙인다.
    # 학습·제출 모두 전체 클래스를 쓴다 (test에 56종이 아닌 알약도 있음, 이슈 #31). 검증 정답은 56종뿐이라
    # 검증 채점에는 영향이 없다.
    extra_ids = sorted({c["id"] for e in args.extra
                        for c in json.loads(e.read_text(encoding="utf-8"))["categories"]} - set(team_ids))
    cat_ids = team_ids + extra_ids
    cat_to_label = {cat: i + 1 for i, cat in enumerate(cat_ids)}  # 0은 배경, 1~56은 팀 56종
    label_to_cat = {label: cat for cat, label in cat_to_label.items()}
    (out_dir / "classes.json").write_text(json.dumps({"team": team_ids, "extra": extra_ids}), encoding="utf-8")

    # 증강: 밝기/대비만 (좌우 반전은 각인 글자가 거울상이 되어 쓰지 않음) — 개인 실험 ep25 설정과 같음
    bbox_params = A.BboxParams(format="pascal_voc", label_fields=["labels"])
    train_tf = A.Compose([A.RandomBrightnessContrast(brightness_limit=0.2, contrast_limit=0.2, p=0.5), ToTensorV2()],
                         bbox_params=bbox_params)
    datasets = [CocoDataset(team_train, TRAIN_IMAGES, train_tf, cat_to_label)]
    for extra in args.extra:
        datasets.append(CocoDataset(extra, extra.parent / "images", train_tf, cat_to_label))
    train_ds = torch.utils.data.ConcatDataset(datasets)
    loader = torch.utils.data.DataLoader(train_ds, batch_size=args.batch, shuffle=True,
                                         collate_fn=collate, num_workers=0)

    validation, _, truth = load_validation(TEAM)
    model = build_model(len(cat_ids) + 1, arch=args.model).to(DEVICE)
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.SGD(params, lr=args.lr, momentum=0.9, weight_decay=1e-4)
    steps = len(loader)
    warmup = torch.optim.lr_scheduler.LinearLR(optimizer, start_factor=0.1, total_iters=steps)
    cosine = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, (args.epochs - 1) * steps))
    scheduler = torch.optim.lr_scheduler.SequentialLR(optimizer, [warmup, cosine], milestones=[steps])

    print(f"장치 {DEVICE} | 학습 사진 {len(train_ds)}장 ({' + '.join(str(len(d)) for d in datasets)}) | "
          f"검증 {len(validation)}장 | 클래스 {len(cat_ids)}개 (팀 {len(team_ids)} + 추가 {len(extra_ids)}) | "
          f"epoch {args.epochs}", flush=True)
    best, best_epoch, history, start = -1.0, 0, [], time.time()
    for epoch in range(1, args.epochs + 1):
        model.train()
        total = 0.0
        for images, targets in loader:
            images = [image.to(DEVICE) for image in images]
            targets = [{k: v.to(DEVICE) for k, v in t.items()} for t in targets]
            loss = sum(model(images, targets).values())
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            scheduler.step()
            total += loss.item()
            if args.max_iters:
                done = getattr(args, "_done", 0) + 1
                args._done = done
                if done in (5, args.max_iters):
                    print(f"  iter {done}: {(time.time() - start):.1f}s, GPU 최대 "
                          f"{torch.cuda.max_memory_allocated() / 2**30:.2f} GB", flush=True)
                if done >= args.max_iters:
                    print(f"  사진 1장당 {(time.time() - start) / (done * args.batch):.3f}s | "
                          f"전체 1 epoch 예상 {(time.time() - start) / done * steps / 60:.1f}분", flush=True)
                    return
        score, _ = validation_score(model, validation, truth, label_to_cat)
        history.append({"epoch": epoch, "loss": round(total / steps, 4), "val_map": round(score, 5)})
        mark = ""
        if score > best:
            best, best_epoch = score, epoch
            torch.save(model.state_dict(), out_dir / "best.pt")
            mark = "  <- best"
        print(f"[{args.name}] epoch {epoch:2d} loss {total / steps:.3f} 검증 mAP {score:.4f} "
              f"({(time.time() - start) / 60:.1f}분){mark}", flush=True)

    with (out_dir / "history.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(history[0]))
        writer.writeheader()
        writer.writerows(history)

    model.load_state_dict(torch.load(out_dir / "best.pt", map_location=DEVICE))
    val_map, val_preds = validation_score(model, validation, truth, label_to_cat)
    filter_map, filter_preds = validation_score(model, validation, truth, label_to_cat, max_per_image=4)
    write_val_csv(out_dir / "val_predictions.csv", val_preds)
    write_val_csv(out_dir / "val_predictions_filter.csv", filter_preds)
    n_test, n_rows = write_submission(model, out_dir / "submission.csv", label_to_cat)
    minutes = round((time.time() - start) / 60, 1)

    result = {"name": args.name, "model": MODELS[args.model][0], "epochs": args.epochs,
              "batch": args.batch, "lr": args.lr, "seed": args.seed, "augment": "brightness/contrast p=0.5",
              "train_images": len(train_ds), "classes": len(cat_ids), "extra": " + ".join(str(e) for e in args.extra),
              "best_epoch": best_epoch, "val_map": round(val_map, 5), "val_map_filter": round(filter_map, 5),
              "minutes": minutes, "test_images": n_test, "submission_rows": n_rows,
              "device": torch.cuda.get_device_name(0) if DEVICE.type == "cuda" else DEVICE.type,
              "torch": torch.__version__, "note": args.note}
    (out_dir / "result.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    log = OUT_ROOT / "experiments.csv"
    new = not log.exists()
    with log.open("a", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(result))
        if new:
            writer.writeheader()
        writer.writerow(result)

    print("=" * 60)
    print(f"best epoch {best_epoch} | 검증 mAP@[0.75:0.95] {val_map:.5f} | 제출 필터 적용 {filter_map:.5f} | {minutes}분")
    print(f"제출 파일: {out_dir / 'submission.csv'} (test {n_test}장, {n_rows}행)")


if __name__ == "__main__":
    main()
