"""팀 공통 COCO 라벨에서 YOLO 학습용 라벨과 data.yaml을 만든다."""

import filecmp
import json
import os
from pathlib import Path
import shutil
import sys


ROOT = Path(__file__).resolve().parent.parent
RAW_IMAGES = ROOT / "data/raw/train_images"
TEAM = ROOT / "data/processed/team_baseline"
OUTPUT = ROOT / "data/processed/team_baseline_yolo"
SPLITS = {"train": "train_annotations.json", "val": "validation_annotations.json"}
SPLIT_KEYS = {"train": "train", "val": "validation"}   # train_val_split.json의 키
DECIMALS = 6
MAX_ERROR_PX = 0.01


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def coco_to_yolo(box, width, height):
    # COCO 좌상단 xywh(픽셀) → YOLO 중심 xywh(0~1)
    x, y, w, h = box
    return [(x + w / 2) / width, (y + h / 2) / height, w / width, h / height]


def yolo_to_coco(box, width, height):
    cx, cy, w, h = box
    w_px, h_px = w * width, h * height
    return [cx * width - w_px / 2, cy * height - h_px / 2, w_px, h_px]


def boxes_by_image(coco):
    images = {image["id"]: image for image in coco["images"]}
    rows = {image["file_name"]: [] for image in images.values()}
    for ann in sorted(coco["annotations"], key=lambda row: row["id"]):
        rows[images[ann["image_id"]]["file_name"]].append(ann)
    return {image["file_name"]: image for image in images.values()}, rows


def label_texts(coco, class_index):
    images, rows = boxes_by_image(coco)
    texts = {}
    for name, anns in rows.items():
        width, height = images[name]["width"], images[name]["height"]
        lines = []
        for ann in anns:
            values = coco_to_yolo(ann["bbox"], width, height)
            if not all(0 <= v <= 1 for v in values):
                raise ValueError(f"YOLO 좌표가 0~1 범위를 벗어납니다. annotation_id={ann['id']}")
            lines.append(f"{class_index[ann['category_id']]} "
                         + " ".join(f"{v:.{DECIMALS}f}" for v in values))
        texts[name] = "".join(line + "\n" for line in lines)
    return texts


def verify(coco, texts, category_ids):
    # 만든 라벨을 다시 읽어 원래 COCO 박스·클래스와 대조한다.
    images, rows = boxes_by_image(coco)
    worst = 0.0
    for name, anns in rows.items():
        lines = [line.split() for line in texts[name].splitlines() if line]
        if len(lines) != len(anns):
            raise ValueError(f"박스 개수가 다릅니다. {name}")
        width, height = images[name]["width"], images[name]["height"]
        for ann, (index, *values) in zip(anns, lines):
            if category_ids[int(index)] != ann["category_id"]:
                raise ValueError(f"클래스 매핑이 다릅니다. annotation_id={ann['id']}")
            back = yolo_to_coco(list(map(float, values)), width, height)
            worst = max(worst, max(abs(p - q) for p, q in zip(ann["bbox"], back)))
    if worst > MAX_ERROR_PX:
        raise ValueError(f"왕복 변환 오차가 큽니다. {worst:.4f}px")
    return worst


def data_yaml(category_ids, names):
    # Ultralytics는 path가 절대 경로여야 실행 위치와 무관하게 찾는다.
    lines = [f"path: {json.dumps(str(OUTPUT))}", "train: images/train", "val: images/val", "names:"]
    lines += [f"  {i}: {json.dumps(names[cid], ensure_ascii=False)}"
              for i, cid in enumerate(category_ids)]
    return "\n".join(lines) + "\n"


def write(files, links):
    # 기존 결과와 같으면 그대로 두고, 다르면 덮어쓰지 않고 중단한다.
    for relative, text in files.items():
        path = OUTPUT / relative
        if path.exists():
            if path.read_text(encoding="utf-8") != text:
                raise FileExistsError(f"기존 파일이 이번 결과와 다릅니다. 폴더를 옮긴 뒤 실행하세요. {path}")
            continue
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
    for relative, target in links.items():
        path = OUTPUT / relative
        if not target.is_file():
            raise FileNotFoundError(f"원본 이미지가 없습니다. {target}")
        if path.exists():
            # 같은 파일(링크)이거나 내용이 같은 복사본이면 그대로 둔다.
            if not (path.samefile(target) or filecmp.cmp(path, target, shallow=False)):
                raise FileExistsError(f"기존 이미지가 원본과 다릅니다. {path}")
            continue
        path.parent.mkdir(parents=True, exist_ok=True)
        try:
            os.link(target, path)   # 하드 링크: Windows도 권한 없이 가능, 용량 추가 없음
        except OSError:
            shutil.copy2(target, path)   # 다른 드라이브 등 링크가 안 되면 복사


def main():
    if not TEAM.is_dir():
        raise FileNotFoundError("팀 공통 데이터가 없습니다. python scripts/setup_team.py부터 실행하세요.")

    train = read_json(TEAM / SPLITS["train"])
    split_list = read_json(TEAM / "train_val_split.json")
    category_ids = sorted(row["id"] for row in train["categories"])
    names = {row["id"]: row["name"] for row in train["categories"]}
    class_index = {cid: i for i, cid in enumerate(category_ids)}   # 원래 ID → YOLO 순번

    files, links, summary = {}, {}, []
    for split, filename in SPLITS.items():
        coco = read_json(TEAM / filename)
        if sorted(row["id"] for row in coco["categories"]) != category_ids:
            raise ValueError(f"학습과 {split}의 클래스 목록이 다릅니다.")
        # 팀 분할 목록과 라벨 JSON의 이미지가 정확히 같은지 확인한다.
        expected = set(split_list[SPLIT_KEYS[split]])
        actual = {image["file_name"] for image in coco["images"]}
        if actual != expected:
            raise ValueError(f"{split} 라벨이 팀 분할 목록과 다릅니다. "
                             f"목록에만 {len(expected - actual)}장, 라벨에만 {len(actual - expected)}장")
        counts = (len(coco["images"]), len(coco["annotations"]))
        texts = label_texts(coco, class_index)
        worst = verify(coco, texts, category_ids)
        for name, text in texts.items():
            files[f"labels/{split}/{Path(name).stem}.txt"] = text
            links[f"images/{split}/{name}"] = RAW_IMAGES / name
        summary.append(f"{split} {counts[0]}장·{counts[1]}박스(오차 {worst:.4f}px)")

    files["data.yaml"] = data_yaml(category_ids, names)
    # 예측 결과를 원래 category_id로 되돌릴 때 사용한다.
    files["class_map.json"] = json.dumps(
        {str(i): cid for i, cid in enumerate(category_ids)}, indent=2) + "\n"
    write(files, links)
    return summary, len(category_ids)


if __name__ == "__main__":
    try:
        summary, n_classes = main()
    except (OSError, ValueError, KeyError) as error:
        sys.exit(f"YOLO 변환 실패: {error}")
    print(f"YOLO 변환 완료 | 클래스 {n_classes}개 | " + " | ".join(summary))
    print(f"결과 폴더 {OUTPUT.relative_to(ROOT).as_posix()}/")