"""Index all annotated pill classes in the five downloaded original AI Hub bundles."""

import argparse
import csv
import io
import json
import re
import tarfile
import zipfile
from bisect import bisect_right
from collections import Counter, defaultdict
from hashlib import sha256
from itertools import combinations
from math import isfinite
from pathlib import Path, PurePosixPath
from tempfile import TemporaryDirectory

import cv2
import numpy as np



def codes(name):
    match = re.match(r"^K-([0-9]+(?:-[0-9]+)*)_", name)
    return tuple(sorted(map(int, match[1].split("-")))) if match else ()


def class_code(text):
    return int(text.removeprefix("K-"))


def bounds(annotation, image):
    box = annotation.get("bbox")
    if (annotation.get("image_id") != image["id"] or annotation.get("ignore")
            or annotation.get("iscrowd") or not isinstance(box, list) or len(box) != 4
            or not all(type(value) in (int, float) and isfinite(value) for value in box)):
        return None
    x, y, width, height = box
    if 0 <= x < x + width <= image["width"] and 0 <= y < y + height <= image["height"]:
        return tuple(box)
    return None


def known_product_map(directory):
    products = defaultdict(set)
    for path in directory.rglob("*.json"):
        label = json.loads(path.read_bytes())
        [image] = label["images"]
        category = class_code(path.parent.name)
        if category != int(image["dl_idx"]):
            raise ValueError(f"Local class code disagrees with dl_idx: {path.name}")
        products[category].add(str(image["item_seq"]))
    if len(products) != 56 or any(len(ids) != 1 for ids in products.values()):
        raise ValueError("Unexpected team product mapping.")
    return {category: ids.pop() for category, ids in products.items()}


class ZipParts(io.RawIOBase):
    """Read the inner ZIP directly across byte-offset parts in an uncompressed TAR."""

    def __init__(self, stream, members):
        self.stream = stream
        self.parts = []
        size = 0
        for start, member in sorted(members, key=lambda item: item[0]):
            if start != size:
                raise ValueError(f"Missing or overlapping ZIP part at {start}")
            self.parts.append((start, member.offset_data, member.size))
            size += member.size
        self.starts = [start for start, _, _ in self.parts]
        self.size = size
        self.position = 0

    def seekable(self):
        return True

    def tell(self):
        return self.position

    def seek(self, offset, whence=0):
        base = (0, self.position, self.size)[whence]
        if base + offset < 0:
            raise OSError("Negative ZIP position")
        self.position = base + offset
        return self.position

    def read(self, size=-1):
        available = max(0, self.size - self.position)
        remaining = available if size < 0 else min(size, available)
        chunks = []
        while remaining:
            start, tar_offset, part_size = self.parts[bisect_right(self.starts, self.position) - 1]
            offset = self.position - start
            length = min(remaining, part_size - offset)
            self.stream.seek(tar_offset + offset)
            chunk = self.stream.read(length)
            if len(chunk) != length:
                raise OSError("Truncated TAR")
            chunks.append(chunk)
            remaining -= length
            self.position += length
        return b"".join(chunks)


def archive_members(tar, prefix):
    for member in tar:
        if not member.isfile():
            continue
        part = re.fullmatch(re.escape(prefix) + r"\.zip\.part(\d+)", PurePosixPath(member.name).name)
        if part is None:
            raise ValueError(f"Unexpected image TAR member: {member.name}")
        yield int(part[1]), member


def pixel_hash(image):
    header = f"{image.shape}:".encode("ascii")
    hasher = sha256(header)
    hasher.update(image)
    return hasher.hexdigest()


def pixels(data):
    return cv2.imdecode(np.frombuffer(data, dtype=np.uint8), cv2.IMREAD_COLOR)


def put_csv(path, rows):
    with path.open("x", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def fingerprint(image):
    # 64비트 DCT 지문을 비교한다. 가까운 값은 육안 확인 대상으로 표시한다.
    luminance = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    reduced = cv2.resize(luminance, (32, 32), interpolation=cv2.INTER_AREA).astype(np.float32)
    low = cv2.dct(reduced)[:8, :8].flatten()
    bits = low > np.median(low[1:])
    bits[0] = False
    return int.from_bytes(np.packbits(bits).tobytes(), "big")


ARCHIVES = ("TS_1", "TS_3", "TS_4", "TS_6", "VS_1")
SIMILARITY_THRESHOLD = 10


def pill_code(value):
    match = re.fullmatch(r"K-([0-9]+)", value)
    if not match:
        raise ValueError("invalid_drug_code")
    return int(match[1])


def label_index(path, known):
    records = defaultdict(list)
    issues = defaultdict(set)
    counts = Counter()
    with tarfile.open(path, "r:") as outer:
        members = list(archive_members(outer, path.stem))
        with path.open("rb") as stream, zipfile.ZipFile(ZipParts(stream, members)) as labels:
            for member in labels.infolist():
                entry = PurePosixPath(member.filename)
                if member.is_dir() or entry.suffix.lower() != ".json" or "__MACOSX" in entry.parts:
                    continue
                name = entry.stem + ".png"
                counts["json_files"] += 1
                try:
                    code = pill_code(entry.parent.name)
                    label = json.loads(labels.read(member))
                    [image] = label["images"]
                    [annotation] = label["annotations"]
                    product = str(image["item_seq"])
                    if (image["file_name"] != name or code not in codes(name)
                            or pill_code(image["drug_N"]) != code or int(image["dl_idx"]) + 1 != code):
                        issues[name].add("class_or_filename_mismatch")
                        continue
                    if not product.isascii() or not product.isdecimal() or (code in known and known[code] != product):
                        issues[name].add("product_code_mismatch")
                        continue
                    box = bounds(annotation, image)
                    if box is None:
                        issues[name].add("invalid_box")
                        continue
                    row = (code, box, (image["width"], image["height"]), product, image["dl_name"], member.filename)
                    records[name].append(row)
                except (KeyError, ValueError, TypeError, AttributeError, zipfile.BadZipFile):
                    issues[name].add("unreadable_or_unexpected_json")
    return records, issues, counts


def box_iou(first, second):
    x1, y1, w1, h1 = first
    x2, y2, w2, h2 = second
    width = max(0, min(x1 + w1, x2 + w2) - max(x1, x2))
    height = max(0, min(y1 + h1, y2 + h2) - max(y1, y2))
    overlap = width * height
    return overlap / (w1 * h1 + w2 * h2 - overlap)


def references(root):
    raw = root / "data/raw"
    split = json.loads((root / "config/train_val_split.json").read_bytes())
    outside = root / "data/processed/ts6_original_ab"
    prior_split = outside / "split.json"
    external_val = json.loads(prior_split.read_bytes())["validation"] if prior_split.is_file() else []
    if not external_val:
        print("Prior TS_6 validation is unavailable. Protecting only team validation and Kaggle test.", flush=True)
    train = list((raw / "train_images").glob("*.png"))
    test = list((raw / "test_images").glob("*.png"))
    if (len(train), len(test), len(split["validation"])) != (232, 842, 44) or len(external_val) not in (0, 23):
        raise ValueError("Expected the existing 232 train, 842 test and 44 + 23 validation images.")
    groups = {codes(name) for name in split["validation"] + external_val}
    validation_files = set(split["validation"])
    exact = {}
    visual = []
    for path in sorted(train + test + [outside / "images/external_val" / name for name in external_val]):
        image = pixels(path.read_bytes())
        if image is None:
            raise ValueError(f"Invalid reference PNG: {path}")
        relative = path.relative_to(root).as_posix()
        exact[pixel_hash(image)] = relative
        if path.parent.name != "train_images" or path.name in validation_files:
            visual.append((fingerprint(image), relative))
    return groups, {path.name for path in train}, exact, visual


def image_entries(archive):
    indexed = defaultdict(list)
    for member in archive.infolist():
        entry = PurePosixPath(member.filename)
        if not member.is_dir() and entry.suffix.lower() == ".png" and "__MACOSX" not in entry.parts:
            indexed[entry.name].append(member)
    return indexed


def panel(image, boxes, known, bundle):
    preview = cv2.resize(image, (244, 320), interpolation=cv2.INTER_AREA)
    scale_x, scale_y = 244 / image.shape[1], 320 / image.shape[0]
    for code, (x, y, w, h), *_ in boxes:
        color = (115, 240, 55) if code in known else (0, 195, 255)
        left, top = round(x * scale_x), round(y * scale_y)
        right, bottom = round((x + w) * scale_x), round((y + h) * scale_y)
        cv2.rectangle(preview, (left, top), (right, bottom), color, 2)
        cv2.putText(preview, f"K-{code:06d}", (left, max(top - 4, 12)), cv2.FONT_HERSHEY_SIMPLEX, 0.4, color, 1)
    preview = cv2.copyMakeBorder(preview, 22, 0, 0, 0, cv2.BORDER_CONSTANT, value=(24, 24, 24))
    cv2.putText(preview, bundle, (8, 15), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (240, 240, 240), 1)
    return preview


def screen_bundle(path, bundle, records, issues, conflicts, known, refs, seen, stats):
    validation_groups, local_names, exact, visual = refs
    audit, accepted, previews = [], [], {}
    with tarfile.open(path, "r:") as outer, path.open("rb") as stream:
        with zipfile.ZipFile(ZipParts(stream, archive_members(outer, path.stem))) as archive:
            indexed = image_entries(archive)
            stats["original_png_entries"] = sum(map(len, indexed.values()))
            stats["label_image_names"] = len(records.keys() | issues.keys())
            # PNG를 ZIP 내부 순서대로 읽고, PNG가 없는 라벨은 뒤에서 점검한다.
            for name in dict.fromkeys([*indexed, *records, *issues]):
                labels = sorted(records.get(name, []))
                group = codes(name)
                matches = indexed.get(name, [])
                entry = matches[0].filename if len(matches) == 1 else ""
                candidate = {"image_bundle": bundle, "image_filename": name, "image_zip_entry": entry,
                             "expected_classes": " ".join(map(str, group)),
                             "valid_label_count": len(labels), "status": "", "detail": ""}
                audit.append(candidate)
                reason = None
                if not group:
                    reason = "invalid_image_filename"
                elif name in issues:
                    reason = "invalid_label"
                    candidate["detail"] = "|".join(sorted(issues[name]))
                elif not labels:
                    reason = "no_json"
                elif tuple(label[0] for label in labels) != group:
                    reason = "incomplete_or_repeated_label"
                elif len({label[2] for label in labels}) != 1:
                    reason = "inconsistent_label_dimensions"
                elif any(label[0] in conflicts for label in labels):
                    reason = "conflicting_product_identity"
                elif any(box_iou(first[1], second[1]) >= 0.95 for first, second in combinations(labels, 2)):
                    reason = "overlapping_duplicate_boxes"
                elif len(matches) != 1:
                    reason = "missing_png" if not matches else "ambiguous_png"
                else:
                    stats["complete_label_png_pairs"] += 1
                if reason is None and group in validation_groups:
                    reason = "held_out_combination"
                if reason is None and name in local_names:
                    reason = "kaggle_train_filename"
                if reason is None:
                    try:
                        image = pixels(archive.read(matches[0]))
                    except (OSError, zipfile.BadZipFile):
                        image = None
                    width, height = labels[0][2]
                    if image is None or image.shape[:2] != (height, width):
                        reason = "invalid_png_or_dimensions"
                if reason is None:
                    digest = pixel_hash(image)
                    if digest in exact or digest in seen:
                        candidate["detail"] = exact.get(digest) or seen[digest]
                        reason = "exact_pixel_duplicate"
                if reason is None:
                    phash = fingerprint(image)
                    nearest = min(((phash ^ target).bit_count(), ref) for target, ref in visual)
                    candidate["nearest_reference"] = nearest[1]
                    candidate["phash_distance"] = nearest[0]
                    if nearest[0] <= SIMILARITY_THRESHOLD:
                        reason = "hold_for_visual_similarity_review"
                if reason is None:
                    reason = "selected"
                    seen[digest] = f"{bundle}/{name}"
                    current = sorted(set(group) & known.keys())
                    new = sorted(set(group) - known.keys())
                    accepted.append({
                        "image_filename": name, "image_bundle": bundle, "image_zip_entry": entry,
                        "label_bundle": bundle.replace("TS_", "TL_").replace("VS_", "VL_"),
                        "width": width, "height": height, "class_ids": " ".join(map(str, group)),
                        "known_class_ids": " ".join(map(str, current)),
                        "new_class_ids": " ".join(map(str, new)),
                        "boxes_xywh": json.dumps([[code, *box] for code, box, *_ in labels]),
                        "label_zip_entries": json.dumps([label[-1] for label in labels], ensure_ascii=False),
                        "decoded_pixel_sha256": digest,
                    })
                    kind = "mixed" if current and new else "new_only" if new else "known_only"
                    stats[kind] += 1
                    if kind in {"mixed", "new_only"} and kind not in previews:
                        previews[kind] = panel(image, labels, known, f"{bundle.split('_조합')[0]} | {kind}")
                candidate["status"] = reason
                stats[reason] += 1
    return accepted, audit, previews


def write_audit(path, audit):
    # DictWriter의 고정 열을 사용해 이미지 누락 행에도 같은 형식을 유지한다.
    header = list(audit[0])
    for field in ("nearest_reference", "phash_distance"):
        if field not in header:
            header.append(field)
    with path.open("x", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=header)
        writer.writeheader()
        writer.writerows(audit)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    root = args.root.resolve()
    output = args.output.resolve()
    if output.exists():
        raise FileExistsError(output)
    cv2.setNumThreads(2)
    known = known_product_map(root / "data/raw/train_annotations")
    external = root / "data/external"
    indexes = {}
    products, names = defaultdict(set), defaultdict(Counter)
    for prefix in ARCHIVES:
        bundle = f"{prefix}_조합"
        label_bundle = bundle.replace("TS_", "TL_").replace("VS_", "VL_")
        records, issues, counts = label_index(external / "labels" / f"{label_bundle}.tar", known)
        indexes[bundle] = (records, issues, counts)
        for labels in records.values():
            for code, _, _, product, name, _ in labels:
                products[code].add(product)
                names[code][name] += 1
    conflicts = {code: sorted(items) for code, items in products.items() if len(items) > 1}
    print(f"Indexed labels in {len(indexes)} bundle pairs. Checking original PNGs.", flush=True)
    refs = references(root)
    all_rows, all_audit, all_previews, counts_by_bundle = [], [], [], {}
    seen = {}
    for bundle, (records, issues, stats) in indexes.items():
        path = external / "images" / f"{bundle}.tar"
        accepted, audit, previews = screen_bundle(path, bundle, records, issues, conflicts, known, refs, seen, stats)
        counts_by_bundle[bundle] = dict(stats)
        all_rows.extend(accepted)
        all_audit.extend(audit)
        all_previews.extend(previews.values())
        print(f"{bundle.split('_조합')[0]} | accepted {len(accepted):,} / source names {len(audit):,}", flush=True)

    if not all_rows or len(all_rows) != len(seen):
        raise ValueError("The selection is empty or contains duplicate images.")
    box_counts, image_counts = Counter(), Counter()
    selected_combinations = set()
    for row in all_rows:
        boxes = json.loads(row["boxes_xywh"])
        expected = codes(row["image_filename"])
        if tuple(box[0] for box in boxes) != expected or expected in refs[0]:
            raise ValueError(f"Selected annotation mismatch: {row['image_filename']}")
        selected_combinations.add(expected)
        box_counts.update(expected)
        image_counts.update(set(expected))
    class_rows = [{
        "aihub_drug_code": f"K-{code:06d}", "aihub_numeric_code": code,
        "known_kaggle_class": int(code in known), "product_code": sorted(products[code])[0],
        "product_name": names[code].most_common(1)[0][0], "images": image_counts[code], "boxes": box_counts[code],
    } for code in sorted(box_counts)]
    status_counts = Counter(row["status"] for row in all_audit)
    summary = {
        "scanned_image_names_by_bundle_total": len(all_audit),
        "selected_images": len(all_rows), "selected_combinations": len(selected_combinations),
        "selected_boxes": sum(box_counts.values()), "selected_classes": len(box_counts),
        "existing_classes": len(box_counts.keys() & known.keys()),
        "additional_aihub_classes": len(box_counts.keys() - known.keys()),
        "additional_classes_are_verified_for_submission": False,
        "image_types": {kind: sum(counts.get(kind, 0) for counts in counts_by_bundle.values())
                        for kind in ("known_only", "mixed", "new_only")},
        "perceptual_hash_review_threshold": SIMILARITY_THRESHOLD,
        "screening_status_counts": dict(status_counts),
        "conflicting_product_codes": conflicts, "per_bundle": counts_by_bundle,
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as temporary:
        staging = Path(temporary) / "selection"
        staging.mkdir()
        put_csv(staging / "manifest.csv", all_rows)
        put_csv(staging / "class_counts.csv", class_rows)
        write_audit(staging / "audit.csv", all_audit)
        (staging / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
                                              encoding="utf-8")
        if all_previews:
            while len(all_previews) % 5:
                all_previews.append(np.zeros_like(all_previews[0]))
            sheet = np.vstack([np.hstack(all_previews[i:i+5]) for i in range(0, len(all_previews), 5)])
            ok, png = cv2.imencode(".png", sheet)
            if not ok:
                raise ValueError("Failed to encode review previews.")
            (staging / "review_examples.png").write_bytes(png.tobytes())
        staging.rename(output)
    print(json.dumps({key: value for key, value in summary.items() if key not in
                      {"per_bundle", "conflicting_product_codes"}}, ensure_ascii=True, indent=2), flush=True)


if __name__ == "__main__":
    main()
