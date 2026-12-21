"""원본 라벨 JSON 네 개를 읽어 박스 보정을 적용한 사본을 만든다."""

import argparse
import json
from math import isfinite
from pathlib import Path
import re
from struct import unpack
from tempfile import TemporaryDirectory


RAW_DIR = Path("data/raw")
OUTPUT_DIR = Path("data/processed/bbox_review_output")
CORRECTIONS_FILE = Path(__file__).resolve().parent.parent / "config/bbox_corrections.json"
REQUIRED_DIRS = ("test_images", "train_annotations", "train_images")


def find_data_paths():
    # 터미널이 어디서 열려도 이 스크립트가 속한 저장소를 기준으로 찾는다.
    root = Path(__file__).resolve().parent.parent
    return root / RAW_DIR, root / OUTPUT_DIR


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def in_bounds(box, width, height):
    x, y, w, h = box
    return all(isfinite(v) for v in box) and 0 <= x < x + w <= width and 0 <= y < y + h <= height


def label_path(png_name, class_code):
    # 원본 폴더의 조합명·클래스·파일명 구조를 유지한다.
    stem = Path(png_name).stem
    combo = stem.split("_", 1)[0]
    if not re.fullmatch(r"K-\d{6}(?:-\d{6})+_[0-9_]+\.png", png_name):
        raise ValueError(f"이미지 파일명 형식을 확인하세요. {png_name}")
    if not re.fullmatch(r"K-\d{6}", class_code) or class_code[2:] not in combo[2:].split("-"):
        raise ValueError(f"이미지 조합에 없는 클래스입니다. {class_code}")
    return Path(f"{combo}_json") / class_code / f"{stem}.json"


def get_annotation(document, fix, annotation_id, class_code):
    images = [row for row in document["images"]
              if row["id"] == fix["image_id"] and row["file_name"] == fix["png_name"]]
    matching = [row for row in document["annotations"] if row["id"] == annotation_id]
    if (len(images) != 1 or len(matching) != 1
            or matching[0]["image_id"] != images[0]["id"]
            or f"K-{matching[0]['category_id']:06d}" != class_code):
        raise ValueError(f"라벨의 이미지 또는 클래스 ID가 보정 목록과 다릅니다. {annotation_id}")
    return images[0], matching[0]


def read_png_size(path):
    with path.open("rb") as stream:
        header = stream.read(24)
    if len(header) != 24 or header[:8] != b"\x89PNG\r\n\x1a\n" or header[12:16] != b"IHDR":
        raise ValueError(f"PNG 헤더를 확인하세요. {path}")
    return unpack(">II", header[16:24])


def prepare_correction(raw_dir, fix):
    png_name, class_code = fix["png_name"], fix["class_code"]
    relative = label_path(png_name, class_code)
    document = read_json(raw_dir / "train_annotations" / relative)
    ann_id = fix["annotation_id"]
    image, row = get_annotation(document, fix, ann_id, class_code)
    if row["bbox"] != fix["bbox_before"] or row.get("segmentation"):
        raise ValueError(f"원래 박스 좌표 또는 세그멘테이션을 확인하세요. {ann_id}")

    # JSON의 이미지 크기와 실제 PNG의 픽셀 크기를 대조한다.
    width, height = read_png_size(raw_dir / "train_images" / png_name)
    if (width, height) != (image["width"], image["height"]):
        raise ValueError(f"이미지 크기가 라벨과 다릅니다. {png_name}")

    new_box = fix["bbox"]
    if not in_bounds(new_box, width, height) or new_box == row["bbox"]:
        raise ValueError(f"새 박스의 위치와 크기를 확인하세요. {ann_id}")
    if fix["reason"] == "out_of_bounds":
        if in_bounds(row["bbox"], width, height):
            raise ValueError(f"기존 박스가 이미지 안에 있습니다. {ann_id}")
    elif fix["reason"] == "duplicate":
        # 다른 클래스의 정상 박스는 유지하고 잘못 겹친 박스만 이동한다.
        kept_class = fix["retained_class_code"]
        kept_doc = read_json(raw_dir / "train_annotations" / label_path(png_name, kept_class))
        _, kept = get_annotation(kept_doc, fix, fix["retained_annotation_id"], kept_class)
        if kept_class == class_code or kept["bbox"] != row["bbox"]:
            raise ValueError(f"원래 좌표를 공유하는 다른 클래스 박스를 확인하세요. {ann_id}")
    else:
        raise ValueError(f"알 수 없는 보정 이유입니다. {fix['reason']}")

    # 같은 사진의 다른 객체 박스와 새 좌표가 중복되는지도 확인한다.
    label_dir = raw_dir / "train_annotations" / relative.parent.parent
    for sibling in label_dir.glob(f"*/{relative.name}"):
        for other in read_json(sibling)["annotations"]:
            if other["image_id"] == image["id"] and other["id"] != ann_id and other["bbox"] == new_box:
                raise ValueError(f"새 좌표가 다른 박스와 겹칩니다. {ann_id}")

    row["bbox"] = new_box
    row["area"] = new_box[2] * new_box[3]
    return relative, document


def main(argv=None):
    parser = argparse.ArgumentParser(
        description=__doc__,
        epilog="팀 공통 세팅은 python scripts/setup_team.py를 사용하세요. 기본 출력은 data/processed/bbox_review_output입니다.",
    )
    parser.add_argument(
        "corrections", nargs="?", type=Path, default=CORRECTIONS_FILE,
        help="보정 목록 JSON (기본값: config/bbox_corrections.json)",
    )
    parser.add_argument(
        "output_dir", nargs="?", type=Path,
        help="보정 JSON을 저장할 새 폴더 (기본값: data/processed/bbox_review_output)",
    )
    parser.add_argument("--raw-dir", type=Path, help="별도 원본 경로 (기본값: 프로젝트에서 data/raw 탐색)")
    args = parser.parse_args(argv)
    default_raw, default_output = find_data_paths()
    raw_dir = (args.raw_dir or default_raw).resolve()
    output_dir = (args.output_dir or default_output).resolve()

    # 저장소 기준 공통 폴더 구조를 먼저 확인한다. 박스 보정에는 학습 데이터만 읽는다.
    missing = [name for name in REQUIRED_DIRS if not (raw_dir / name).is_dir()]
    if missing:
        raise FileNotFoundError(f"공통 데이터 경로 {raw_dir}에서 찾지 못한 폴더: {', '.join(missing)}")
    if output_dir.is_relative_to(raw_dir):
        raise ValueError("출력 폴더를 원본 데이터 바깥에 지정하세요.")
    if output_dir.exists():
        raise FileExistsError(f"보정 출력 폴더가 이미 있습니다. {output_dir}")
    if not args.corrections.is_file():
        raise FileNotFoundError(f"팀에서 공유한 보정 목록 JSON을 찾을 수 없습니다. {args.corrections}")

    fixes = read_json(args.corrections)["bbox_corrections"]
    reasons = [fix["reason"] for fix in fixes]
    if (len(fixes) != 4 or reasons.count("out_of_bounds") != 1 or reasons.count("duplicate") != 3
            or len({fix["png_name"] for fix in fixes}) != 4):
        raise ValueError("서로 다른 사진 네 장의 범위 밖 보정 1건과 중복 박스 보정 3건이 필요합니다.")
    results = [prepare_correction(raw_dir, fix) for fix in fixes]

    # 네 건 모두 검증한 뒤 완성된 사본을 한 폴더에 모은다.
    output_dir.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=f".{output_dir.name}-", dir=output_dir.parent) as temp_dir:
        staged = Path(temp_dir) / "labels"
        for relative, document in results:
            target = staged / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(json.dumps(document, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        if output_dir.exists():
            raise FileExistsError(output_dir)
        staged.rename(output_dir)
    print(f"범위 밖 1건 · 중복 3건 보정 완료 | {output_dir}")


if __name__ == "__main__":
    main()
