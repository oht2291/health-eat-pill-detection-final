"""AI Hub 경구약제 '조합' 데이터에서 우리 56종만 찍힌 사진을 꺼내 팀 COCO 형식으로 만든다.

하는 일
1. 라벨 zip(TL_n/VL_n_조합)에서 '사진 속 알약이 전부 우리 56종'인 사진을 고른다.
2. 이미지 zip 조각(TS_n/VS_n_조합.zip.part*)을 이어 붙이지 않고 하나처럼 읽어 그 사진만 꺼낸다.
3. 알약 한 개당 하나씩 있는 라벨 json을 사진 한 장 단위로 합쳐 COCO json을 만든다.
4. 박스 누락·이미지 밖 좌표·중복 박스가 있는 사진은 제외하고 이유를 기록한다.
5. 대회 test/train 사진과 같은(또는 거의 같은) 사진이 없는지 해시로 검사한다.

사용 금지 파일(TL_2_조합, TS_2_조합)은 읽지 않는다.

실행 (저장소 루트에서):
    python scripts/aihub_extract_clean.py --labels-dir ../labels --images-dir ../images
"""

import argparse
import hashlib
import io
import json
import re
import unicodedata
import zipfile
from collections import defaultdict
from pathlib import Path

from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data/raw"
TEAM_TRAIN = ROOT / "data/processed/team_baseline/train_annotations.json"
FORBIDDEN = {"TL_2_조합", "TS_2_조합"}
ID_OFFSET = 1_000_000  # 팀 이미지/박스 id와 겹치지 않게 큰 수부터 시작


class MultiPartFile(io.RawIOBase):
    """part0, part1073741824 … 조각 파일들을 하나의 파일처럼 읽는다 (디스크에 합치지 않음)."""

    def __init__(self, parts):
        # 'xxx.zip.part1073741824' → 시작 위치 1073741824. 조각이 아닌 'xxx.zip' 한 개면 시작 위치 0
        offsets = sorted((int(m.group(1)) if (m := re.search(r"part(\d+)$", p.name)) else 0, p) for p in parts)
        self.parts, start = [], 0
        for offset, path in offsets:
            if offset != start:
                raise ValueError(f"조각이 빠졌습니다: {path.name} (예상 시작 위치 {start})")
            size = path.stat().st_size
            self.parts.append((offset, size, path))
            start += size
        self.size, self.pos, self.handles = start, 0, {}

    def readable(self):
        return True

    def seekable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, offset, whence=0):
        self.pos = {0: offset, 1: self.pos + offset, 2: self.size + offset}[whence]
        return self.pos

    def readinto(self, buffer):
        for offset, size, path in self.parts:
            if offset <= self.pos < offset + size:
                handle = self.handles.setdefault(path, open(path, "rb"))
                handle.seek(self.pos - offset)
                data = handle.read(min(len(buffer), offset + size - self.pos))
                buffer[: len(data)] = data
                self.pos += len(data)
                return len(data)
        return 0

    def close(self):
        for handle in self.handles.values():
            handle.close()
        super().close()


def find_archives(directory):
    """폴더 안의 조합 zip을 {'TS_3_조합': [조각 경로, ...]}로 모은다.

    맥은 한글 파일 이름을 자모로 쪼개서(NFD) 저장할 때가 있어 '*_조합.zip' 검색에 안 걸린다.
    그래서 이름을 NFC로 바꾼 뒤 비교한다 (금지 파일 검사도 이 이름으로 한다).
    """
    found = defaultdict(list)
    for path in Path(directory).rglob("*"):
        name = unicodedata.normalize("NFC", path.name)
        match = re.fullmatch(r"(.+_조합)\.zip(?:\.part\d+)?", name)
        if match and path.is_file() and not is_junk(name):
            found[match.group(1)].append(path)
    return found


def check_forbidden(*groups):
    used = FORBIDDEN & set().union(*groups)
    if used:
        raise SystemExit(f"사용 금지 파일이 폴더에 있습니다: {sorted(used)} → 폴더에서 빼고 다시 실행하세요")


def archive_source(parts):
    """조각 목록을 zipfile이 읽을 수 있는 대상으로 (조각이 하나면 그 경로 그대로)."""
    return parts[0] if len(parts) == 1 else io.BufferedReader(MultiPartFile(parts), 1 << 20)


def pill_codes(file_name):
    """'K-016548-019607-..._70_000_200.png' → [16548, 19607, ...]"""
    return [int(code) for code in re.findall(r"\d+", file_name.split("_")[0])]


def is_junk(name):
    # 맥에서 만든 '._' 숨김 파일은 무시한다.
    return Path(name).name.startswith("._")


def iou(a, b):
    ax2, ay2, bx2, by2 = a[0] + a[2], a[1] + a[3], b[0] + b[2], b[1] + b[3]
    w = max(0, min(ax2, bx2) - max(a[0], b[0]))
    h = max(0, min(ay2, by2) - max(a[1], b[1]))
    inter = w * h
    union = a[2] * a[3] + b[2] * b[3] - inter
    return inter / union if union else 0.0


def average_hash(image, size=16):
    """사진을 16x16 흑백으로 줄여 밝기 평균보다 밝은 칸을 1로 표시한 지문(256비트)."""
    small = image.convert("L").resize((size, size), Image.BILINEAR)
    pixels = list(small.tobytes())
    mean = sum(pixels) / len(pixels)
    return sum(1 << i for i, value in enumerate(pixels) if value > mean)


def hamming(a, b):
    return bin(a ^ b).count("1")


SIMILAR_THRESHOLD = 10   # PR #29(screen_aihub_original.py)와 같은 기준


def dct_fingerprint(png_bytes):
    """64비트 DCT 지문 (PR #29와 같은 계산). 비슷한 장면일수록 비트 차이가 작다."""
    import cv2
    import numpy as np
    image = cv2.imdecode(np.frombuffer(png_bytes, np.uint8), cv2.IMREAD_COLOR)
    luminance = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    reduced = cv2.resize(luminance, (32, 32), interpolation=cv2.INTER_AREA).astype(np.float32)
    low = cv2.dct(reduced)[:8, :8].flatten()
    bits = low > np.median(low[1:])
    bits[0] = False
    return int.from_bytes(np.packbits(bits).tobytes(), "big")


def similarity_references():
    """비교 기준: Kaggle test 842장 + 팀 검증 44장의 DCT 지문."""
    split = json.loads((ROOT / "config/train_val_split.json").read_text(encoding="utf-8"))
    paths = sorted((RAW / "test_images").glob("*.png")) + [RAW / "train_images" / n for n in split["validation"]]
    return [(dct_fingerprint(p.read_bytes()), f"{p.parent.name}/{p.name}") for p in paths]


def nearest_reference(fingerprint, references):
    """(가장 가까운 기준과의 비트 차이, 기준 이름)"""
    return min((hamming(fingerprint, f), name) for f, name in references)


def collect_labels(label_zip, our_classes):
    """라벨 zip에서 '전부 56종'인 사진의 라벨 json을 사진 이름별로 모은다."""
    per_image = defaultdict(list)
    with zipfile.ZipFile(label_zip) as archive:
        for name in archive.namelist():
            if not name.endswith(".json") or is_junk(name):
                continue
            image_name = Path(name).stem + ".png"
            codes = pill_codes(image_name)
            if codes and all(code in our_classes for code in codes):
                per_image[image_name].append(json.loads(archive.read(name).decode("utf-8")))
    return per_image


def build_record(image_name, label_jsons):
    """알약별 json 여러 개 → (이미지 정보, 박스 목록, 문제 목록)."""
    info = label_jsons[0]["images"][0]
    width, height = info["width"], info["height"]
    boxes, problems = [], []
    for data in label_jsons:
        # AI Hub 원본의 category_id는 1 같은 임시 번호이고, dl_idx는 알약 코드보다 1 작다(1899).
        # 대회 데이터처럼 알약 코드 drug_N('K-001900')의 숫자(1900)를 클래스로 쓴다.
        code = int(re.findall(r"\d+", data["images"][0]["drug_N"])[0])
        for ann in data.get("annotations", []):
            if len(ann["bbox"]) != 4:
                problems.append(f"좌표 개수 오류 {ann['bbox']}")
                continue
            x, y, w, h = ann["bbox"]
            if w <= 0 or h <= 0 or x < 0 or y < 0 or x + w > width or y + h > height:
                problems.append(f"이미지 밖 좌표 {ann['bbox']}")
            boxes.append({"bbox": [x, y, w, h], "category_id": code})
    expected = pill_codes(image_name)
    if sorted(b["category_id"] for b in boxes) != sorted(expected):
        problems.append(f"박스 클래스 {sorted(b['category_id'] for b in boxes)} ≠ 파일명 알약 {sorted(expected)}")
    for i in range(len(boxes)):
        for j in range(i + 1, len(boxes)):
            if iou(boxes[i]["bbox"], boxes[j]["bbox"]) > 0.9:
                problems.append("거의 같은 위치의 중복 박스")
    return (width, height), boxes, problems


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--labels-dir", type=Path, required=True)
    parser.add_argument("--images-dir", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=ROOT / "data/external/aihub_clean")
    parser.add_argument("--preview", type=int, default=6, help="박스를 그려 저장할 확인용 사진 수")
    args = parser.parse_args()

    team = json.loads(TEAM_TRAIN.read_text(encoding="utf-8"))
    categories = team["categories"]
    our_classes = {c["id"] for c in categories}

    label_zips = find_archives(args.labels_dir)
    image_parts = find_archives(args.images_dir)
    check_forbidden(label_zips, image_parts)

    out_images = args.out / "images"
    out_images.mkdir(parents=True, exist_ok=True)
    coco = {"images": [], "annotations": [], "categories": categories}
    report = {"per_archive": {}, "excluded": [], "duplicates_with_competition": []}
    image_id, ann_id = ID_OFFSET, ID_OFFSET

    for image_key in sorted(image_parts):
        label_key = image_key.replace("TS_", "TL_").replace("VS_", "VL_")
        if label_key not in label_zips:
            print(f"[건너뜀] {image_key}: 짝 라벨 {label_key} 없음")
            continue
        labels = collect_labels(archive_source(label_zips[label_key]), our_classes)
        source = MultiPartFile(image_parts[image_key])
        with zipfile.ZipFile(io.BufferedReader(source, 1 << 20)) as archive:
            members = {Path(n).name: n for n in archive.namelist()
                       if n.endswith(".png") and not is_junk(n) and not n.endswith("_index.png")}
            kept = missing = 0
            for image_name in sorted(labels):
                if image_name not in members:
                    missing += 1
                    report["excluded"].append({"file": image_name, "archive": image_key, "reason": "이미지 zip에 사진 없음"})
                    continue
                size, boxes, problems = build_record(image_name, labels[image_name])
                if problems:
                    report["excluded"].append({"file": image_name, "archive": image_key, "reason": "; ".join(problems)})
                    continue
                (out_images / image_name).write_bytes(archive.read(members[image_name]))
                image_id += 1
                coco["images"].append({"id": image_id, "file_name": image_name, "width": size[0],
                                       "height": size[1], "source": image_key})
                for box in boxes:
                    ann_id += 1
                    x, y, w, h = box["bbox"]
                    coco["annotations"].append({"area": w * h, "iscrowd": 0, "bbox": [x, y, w, h],
                                                "category_id": box["category_id"], "ignore": 0,
                                                "segmentation": [], "id": ann_id, "image_id": image_id})
                kept += 1
        source.close()
        report["per_archive"][image_key] = {"label_clean": len(labels), "photo_missing": missing, "kept": kept}
        print(f"{image_key}: 라벨상 깨끗한 사진 {len(labels)} → 사진 없음 {missing} → 저장 {kept}")

    # 대회 사진과 중복 검사: 완전히 같은 파일(md5) + 거의 같은 사진(평균 해시 거리 ≤ 10/256)
    competition = {}
    for folder in ("test_images", "train_images"):
        for path in sorted((RAW / folder).glob("*.png")):
            data = path.read_bytes()
            competition[f"{folder}/{path.name}"] = (hashlib.md5(data).hexdigest(),
                                                    average_hash(Image.open(io.BytesIO(data))))
    md5_index = {md5: key for key, (md5, _) in competition.items()}
    for record in coco["images"]:
        data = (out_images / record["file_name"]).read_bytes()
        md5, ahash = hashlib.md5(data).hexdigest(), average_hash(Image.open(io.BytesIO(data)))
        if md5 in md5_index:
            report["duplicates_with_competition"].append({"file": record["file_name"], "match": md5_index[md5], "type": "동일 파일"})
            continue
        best = min(competition.items(), key=lambda item: hamming(ahash, item[1][1]))
        distance = hamming(ahash, best[1][1])
        if distance <= 10:
            report["duplicates_with_competition"].append({"file": record["file_name"], "match": best[0],
                                                          "type": f"거의 같은 사진(거리 {distance})"})

    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "annotations.json").write_text(json.dumps(coco, ensure_ascii=False), encoding="utf-8")
    report["summary"] = {"images": len(coco["images"]), "boxes": len(coco["annotations"]),
                         "classes_present": len({a["category_id"] for a in coco["annotations"]}),
                         "excluded": len(report["excluded"]),
                         "duplicates_with_competition": len(report["duplicates_with_competition"])}
    (args.out / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    # 확인용: 박스와 클래스 번호를 그린 사진 몇 장
    preview = args.out / "preview"
    preview.mkdir(exist_ok=True)
    by_image = defaultdict(list)
    for ann in coco["annotations"]:
        by_image[ann["image_id"]].append(ann)
    step = max(1, len(coco["images"]) // max(1, args.preview))
    for record in coco["images"][::step][: args.preview]:
        image = Image.open(out_images / record["file_name"]).convert("RGB")
        draw = ImageDraw.Draw(image)
        for ann in by_image[record["id"]]:
            x, y, w, h = ann["bbox"]
            draw.rectangle([x, y, x + w, y + h], outline=(255, 0, 0), width=4)
            draw.text((x + 6, y + 6), str(ann["category_id"]), fill=(255, 0, 0))
        image.save(preview / record["file_name"].replace(".png", "_box.jpg"), quality=85)

    print("\n요약:", json.dumps(report["summary"], ensure_ascii=False))
    print("결과 폴더:", args.out)


if __name__ == "__main__":
    main()
