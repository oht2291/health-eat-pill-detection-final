"""TS_1 원천 ZIP과 TL_1 라벨 ZIP에서 블러 학습 세트를 만든다."""

import argparse
import json
import random
import re
from collections import defaultdict
from pathlib import Path
from zipfile import ZipFile


def codes(name):
    prefix = Path(name).stem.split("_")[0]
    if re.fullmatch(r"K-\d{6}(?:-\d{6})+", prefix):
        return frozenset(map(int, prefix.split("-")[1:]))
    return None


def close(mask, target):
    x, y, w, h = mask
    a, b, c, d = target
    return x - 14 < a + c and x + w + 14 > a and y - 14 < b + d and y + h + 14 > b


def candidates(images, labels, team, train, val):
    excluded = {codes(p.name) for p in val}
    if None in excluded:
        raise ValueError("검증 조합을 확인하세요.")
    used = {p.name.casefold() for p in train}
    wanted = {}
    for entry in images.namelist():
        p = Path(entry)
        combo = codes(p.name)
        if p.suffix.lower() not in {".png", ".jpg", ".jpeg"} or not combo:
            continue
        if p.name.casefold() in used or combo in excluded:
            continue
        if len(combo & team) >= 2 and combo - team:
            if p.stem in wanted:
                raise ValueError(f"중복 이미지 {p.name}")
            wanted[p.stem] = entry

    boxes = defaultdict(dict)
    invalid = set()
    for entry in labels.infolist():
        p = Path(entry.filename)
        if p.suffix.lower() != ".json" or p.stem not in wanted:
            continue
        folder = re.fullmatch(r"K-(\d{6})", p.parent.name)
        data = json.loads(labels.read(entry))
        if not folder or len(data["images"]) != 1 or len(data["annotations"]) != 1:
            invalid.add(p.stem)
            continue
        code = int(folder[1])
        info = data["images"][0]
        box = data["annotations"][0].get("bbox", [])
        if (
            code in boxes[p.stem]
            or Path(info["file_name"]).stem != p.stem
            or len(box) != 4
            or not all(isinstance(v, (float, int)) for v in box)
        ):
            invalid.add(p.stem)
            continue
        x, y, w, h = box
        if not (0 <= x < x + w <= info["width"] and 0 <= y < y + h <= info["height"]):
            invalid.add(p.stem)
            continue
        boxes[p.stem][code] = tuple(box)

    valid = {}
    for stem, entry in wanted.items():
        items = boxes[stem]
        if (
            stem in invalid
            or set(items) != codes(stem)
            or len(set(items.values())) != len(items)
        ):
            continue
        keep = {k: v for k, v in items.items() if k in team}
        mask = [v for k, v in items.items() if k not in team]
        if not any(close(m, k) for m in mask for k in keep.values()):
            valid[Path(entry).name] = entry, keep, mask
    return valid


def select(valid):
    groups = defaultdict(list)
    for name in sorted(valid):
        groups[name.split("_")[0]].append(name)
    if len(valid) != 476 or len(groups) != 166:
        raise ValueError(f"후보 수 또는 조합 수 불일치 {len(valid)}, {len(groups)}")
    rng = random.Random(42)
    extra = set(rng.sample([k for k in sorted(groups) if len(groups[k]) >= 2], 34))
    return sorted(
        name for k in sorted(groups) for name in rng.sample(groups[k], 1 + (k in extra))
    )


def render(raw, keep, mask, mapping):
    import cv2
    import numpy as np

    image = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError("이미지 디코딩 실패")
    height, width = image.shape[:2]
    result = image.copy()
    lines = []
    for x, y, w, h in [*mask, *keep.values()]:
        if not (0 <= x < x + w <= width and 0 <= y < y + h <= height):
            raise ValueError("원본 이미지 범위 밖 박스")
    for x, y, w, h in mask:
        roi = image[y : y + h, x : x + w]
        result[y : y + h, x : x + w] = cv2.GaussianBlur(roi, (301, 301), 0)
    for code, (x, y, w, h) in keep.items():
        if not np.array_equal(
            result[y : y + h, x : x + w], image[y : y + h, x : x + w]
        ):
            raise ValueError("유지할 픽셀 변경")
        lines.append(
            f"{mapping[code]} {(x + w / 2) / width:.8f} {(y + h / 2) / height:.8f} "
            f"{w / width:.8f} {h / height:.8f}"
        )
    ok, png = cv2.imencode(".png", result)
    if not ok:
        raise ValueError("PNG 인코딩 실패")
    return png.tobytes(), "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for field in (
        "base_yaml",
        "train_txt",
        "val_txt",
        "images_zip",
        "labels_zip",
        "destination",
    ):
        parser.add_argument(field, type=Path)
    args = parser.parse_args()
    import yaml

    names = yaml.safe_load(args.base_yaml.read_text("utf-8-sig"))["names"]
    mapping = {int(label.split("-")[1]): int(idx) for idx, label in names.items()}
    train, val = [
        [
            Path(line.strip()).resolve()
            for line in path.read_text("utf-8-sig").splitlines()
            if line.strip()
        ]
        for path in (args.train_txt, args.val_txt)
    ]
    split = Path(__file__).resolve().parents[2] / "config/train_val_split.json"
    expected = json.loads(split.read_text("utf-8"))["validation"]
    if (
        len(mapping) != 56
        or set(mapping.values()) != set(range(56))
        or len(train) != len({p.name.casefold() for p in train})
        or len(train) != 274
        or len(val) != 44
        or {p.name for p in val} != set(expected)
        or {p.name.casefold() for p in train} & {p.name.casefold() for p in val}
        or not all(p.is_file() for p in train + val)
    ):
        raise ValueError("56종 매핑 및 학습·검증 목록 확인 필요")
    dest = args.destination.resolve()
    with ZipFile(args.images_zip) as images, ZipFile(args.labels_zip) as labels:
        valid = candidates(images, labels, set(mapping), train, val)
        selected = select(valid)
        if [sum(len(valid[n][i]) for n in selected) for i in (1, 2)] != [445, 355]:
            raise ValueError("유지·마스킹 박스 수 불일치")
        dest.mkdir(parents=True, exist_ok=False)
        (dest / "images").mkdir()
        (dest / "labels").mkdir()
        for name in selected:
            entry, keep, mask = valid[name]
            png, lines = render(images.read(entry), keep, mask, mapping)
            path = dest / "images" / Path(name).with_suffix(".png")
            path.write_bytes(png)
            (dest / "labels" / path.with_suffix(".txt").name).write_text(lines, "utf-8")
            train.append(path)
    (dest / "train.txt").write_text(
        "".join(f"{p.as_posix()}\n" for p in train), "utf-8"
    )
    config = {
        "path": dest.as_posix(),
        "train": "train.txt",
        "val": args.val_txt.resolve().as_posix(),
        "names": names,
    }
    (dest / "dataset.yaml").write_text(yaml.safe_dump(config), "utf-8")


if __name__ == "__main__":
    main()
