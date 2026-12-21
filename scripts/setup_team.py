"""원본 Kaggle 데이터에서 팀 공통 학습·검증 파일을 준비한다."""

from collections import Counter, defaultdict
import json
from pathlib import Path
import re
import sys
from tempfile import TemporaryDirectory

from apply_bbox_corrections import in_bounds, prepare_correction, read_json, read_png_size


ROOT = Path(__file__).resolve().parent.parent
CONFIG = ROOT / "config"
RAW = ROOT / "data/raw"
OUTPUT = ROOT / "data/processed/team_baseline"


def list_images(directory):
    return {path.name for path in directory.glob("*.png") if path.is_file()}


def combination(filename):
    # 촬영 각도가 다른 사진도 파일명 앞쪽의 알약 코드 조합이 같으면 한 그룹이다.
    return tuple(sorted(map(int, filename.split("_", 1)[0][2:].split("-"))))


def read_labels(raw):
    images, name_to_id, categories, boxes = {}, {}, {}, {}
    paths = sorted((raw / "train_annotations").rglob("*.json"))
    if len(paths) != 763:
        raise ValueError(f"원본 라벨 JSON 763개가 필요합니다. 발견 {len(paths)}개")

    corrections = read_json(CONFIG / "bbox_corrections.json")["bbox_corrections"]
    reasons = Counter(fix["reason"] for fix in corrections)
    if reasons != {"duplicate": 3, "out_of_bounds": 1}:
        raise ValueError("중복 3건과 범위 밖 1건의 보정 목록을 확인하세요.")

    # 검증된 기존 보정 함수를 사용한다. 원본 대신 메모리에서 고친 JSON을 읽는다.
    repaired = dict(prepare_correction(raw, fix) for fix in corrections)
    if len(repaired) != 4:
        raise ValueError("서로 다른 원본 JSON 네 개가 필요합니다.")
    patches = {raw / "train_annotations" / relative: label for relative, label in repaired.items()}
    if not patches.keys() <= set(paths):
        raise ValueError("보정 대상 JSON이 원본 목록에 없습니다.")

    for path in paths:
        label = patches[path] if path in patches else read_json(path)
        image_ids = set()
        for entry in label["images"]:
            image = {key: entry[key] for key in ("id", "file_name", "width", "height")}
            image_id, name = image["id"], image["file_name"]
            if (images.setdefault(image_id, image) != image
                    or name_to_id.setdefault(name, image_id) != image_id):
                raise ValueError(f"이미지 ID, 파일명 또는 크기가 충돌합니다. {name}")
            image_ids.add(image_id)
        class_ids = set()
        for category in label["categories"]:
            categories.setdefault(category["id"], category)
            class_ids.add(category["id"])
        for annotation in label["annotations"]:
            ann_id = annotation["id"]
            if (ann_id in boxes or annotation["image_id"] not in image_ids
                    or annotation["category_id"] not in class_ids
                    or annotation.get("ignore") or annotation.get("iscrowd")):
                raise ValueError(f"정답 라벨 ID, 클래스 또는 평가 속성을 확인하세요. {path}")
            image = images[annotation["image_id"]]
            if not in_bounds(annotation["bbox"], image["width"], image["height"]):
                raise ValueError(f"보정 후 범위를 벗어난 박스입니다. {ann_id}")
            boxes[ann_id] = annotation
    return images, name_to_id, categories, boxes, corrections


def collect_assets(raw):
    required = ("train_images", "train_annotations", "test_images")
    missing = [name for name in required if not (raw / name).is_dir()]
    if missing:
        raise FileNotFoundError(f"{raw}에 필요한 폴더가 없습니다. {', '.join(missing)}")
    split = read_json(CONFIG / "train_val_split.json")
    train, validation, holdout = (set(split[key]) for key in ("train", "validation", "holdout"))
    if (tuple(len(split[key]) for key in ("train", "validation", "holdout")) != (180, 44, 8)
            or len(train | validation | holdout) != 232
            or train | validation | holdout != list_images(raw / "train_images")):
        raise ValueError("원본 학습 PNG와 공통 분할(180/44/8)이 일치하지 않습니다.")
    test = list_images(raw / "test_images")
    if len(test) != 842 or any(not re.fullmatch(r"[0-9]+\.png", name) for name in test):
        raise ValueError("숫자 파일명을 가진 원본 테스트 PNG 842장이 필요합니다.")
    if {combination(name) for name in train} & {combination(name) for name in validation}:
        raise ValueError("학습과 검증에 같은 알약 조합이 있습니다.")

    images, names, categories, boxes, corrections = read_labels(raw)
    if names.keys() != train | validation | holdout or len(categories) != 56 or len(boxes) != 763:
        raise ValueError("원본 라벨과 공통 분할이 일치하지 않습니다.")
    for name, image_id in names.items():
        image = images[image_id]
        if read_png_size(raw / "train_images" / name) != (image["width"], image["height"]):
            raise ValueError(f"원본 PNG와 라벨의 크기가 다릅니다. {name}")
    per_image = defaultdict(list)
    for row in boxes.values():
        per_image[row["image_id"]].append(row)
    for name, image_id in names.items():
        rows = per_image[image_id]
        actual = Counter(row["category_id"] for row in rows)
        expected = Counter(combination(name))
        # 보류한 8장은 클래스가 각각 하나씩 부족하고, 나머지는 모두 일치해야 한다.
        if (actual - expected or sum((expected - actual).values()) != int(name in holdout)
                or len({tuple(row["bbox"]) for row in rows}) != len(rows)):
            raise ValueError(f"보류 또는 박스 보정 결과를 확인하세요. {name}")
    for fix in corrections:
        target = train if fix["reason"] == "duplicate" else validation
        if fix["png_name"] not in target:
            raise ValueError(f"보정 사진이 예상한 분할에 없습니다. {fix['png_name']}")

    def subset(selected):
        ids = sorted(names[name] for name in selected)
        return {
            "images": [images[image_id] for image_id in ids],
            "annotations": sorted(
                (row for image_id in ids for row in per_image[image_id]), key=lambda row: row["id"]
            ),
            "categories": [categories[key] for key in sorted(categories)],
        }

    training, evaluation = subset(train), subset(validation)
    if (len(training["annotations"]), len(evaluation["annotations"])) != (599, 147):
        raise ValueError("학습 정답 599개 및 검증 정답 147개가 필요합니다.")
    if len({row["category_id"] for row in evaluation["annotations"]}) != 30:
        raise ValueError("검증 분할의 정답 클래스 30개를 확인하세요.")
    columns = "image_id,category_id,bbox_x,bbox_y,bbox_w,bbox_h,score\n"
    return {
        name: (json.dumps(value, ensure_ascii=False, indent=2) + "\n").encode("utf-8")
        for name, value in (
            ("train_val_split.json", split),
            ("train_annotations.json", training),
            ("validation_annotations.json", evaluation),
        )
    } | {"validation_predictions_template.csv": columns.encode("ascii")}


def setup():
    output = OUTPUT.resolve()
    if output.is_relative_to(RAW.resolve()):
        raise ValueError("공통 결과 폴더가 원본 데이터 폴더를 가리킵니다.")
    assets = collect_assets(RAW)
    if output.exists():
        if not output.is_dir() or not all(
            (output / name).is_file() and (output / name).read_bytes() == content
            for name, content in assets.items()
        ):
            raise FileExistsError(
                f"기존 결과가 이번 기준과 다릅니다. 기존 결과를 별도로 보관한 뒤 실행하세요. {output}"
            )
        return

    # 검사가 끝난 결과만 한 번에 배치한다. 실패해도 기존 실험 파일은 남는다.
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".team_baseline-", dir=output.parent) as temporary:
        staged = Path(temporary) / "result"
        staged.mkdir()
        for name, content in assets.items():
            (staged / name).write_bytes(content)
        if output.exists():
            raise FileExistsError(f"다른 실행이 결과 폴더를 먼저 만들었습니다. {output}")
        staged.rename(output)


if __name__ == "__main__":
    try:
        setup()
    except (OSError, ValueError, KeyError, TypeError) as error:
        sys.exit(f"세팅 실패: {error}")
    print("팀 세팅 완료 | 학습 180장 · 검증 44장 · 누락 보류 8장 · 보정 4건")
    print(f"결과 폴더 {OUTPUT.relative_to(ROOT).as_posix()}/")
