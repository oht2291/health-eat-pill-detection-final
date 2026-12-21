"""팀 라벨 메타데이터에서 모델 클래스에 대응하는 품목명만 읽는다."""

from collections import Counter, defaultdict
import csv
import io
import json
import logging
from pathlib import Path, PurePosixPath
import tarfile
import unicodedata
import zipfile


LOGGER = logging.getLogger(__name__)


def read_model_codes(path, detector_codes):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    indices = {int(row["yolo_index"]): int(row["source_numeric_code"]) for row in rows}
    if (len(rows) != len(indices) or indices != detector_codes or
            any(row["drug_code"] != f'K-{int(row["source_numeric_code"]):06d}' for row in rows)):
        raise ValueError("품목명에 사용할 클래스 매핑이 모델 클래스와 일치하지 않습니다.")
    return {f"K-{code:06d}" for code in indices.values()}


def default_metadata(package):
    # 팀 로컬 데이터가 있는 경우만 사용합니다. 가중치 패키지 단독으로도 실행됩니다.
    roots = [Path.cwd() / "data", package.resolve().parent / "health-eat-pill-detection/data"]
    paths = []
    for root in roots:
        team = root / "processed/team_baseline"
        paths.extend(team / name for name in ("train_annotations.json", "validation_annotations.json")
                     if (team / name).is_file())
        paths.extend(sorted((root / "external/labels").glob("*_조합.tar")))
    return list(dict.fromkeys(path.resolve() for path in paths))


def normalized_name(value):
    return " ".join(unicodedata.normalize("NFC", str(value or "")).split())


def collect_product_names(allowed_codes, paths):
    candidates = defaultdict(set)
    skipped = Counter()

    def add(code, value):
        name = normalized_name(value)
        if code in allowed_codes and name and name.casefold() != "drug" and not name.startswith("K-"):
            candidates[code].add(name)

    for path in paths:
        try:
            if path.suffix.lower() == ".json":
                # 팀 공통 COCO: category id는 원본 품목 숫자 코드입니다.
                document = json.loads(path.read_text(encoding="utf-8-sig"))
                for category in document["categories"]:
                    add(f'K-{int(category["id"]):06d}', category["name"])
            elif path.suffix.lower() == ".tar":
                # AI Hub의 조합 라벨은 tar 안의 단일 ZIP 조각에 있습니다.
                # category id는 대개 1(Drug)이므로 이미지 메타데이터의 두 코드와 상위 경로를 대조합니다.
                with tarfile.open(path, "r:*") as tar:
                    parts = [m for m in tar if m.isfile() and m.name.endswith(".zip.part0")]
                    if len(parts) != 1:
                        skipped["지원하지 않는 아카이브"] += 1
                        continue
                    member = tar.extractfile(parts[0])
                    with zipfile.ZipFile(io.BytesIO(member.read())) as archive:
                        for entry in archive.namelist():
                            if not entry.endswith(".json"):
                                continue
                            try:
                                for image in json.loads(archive.read(entry))["images"]:
                                    code = image.get("dl_mapping_code")
                                    if code not in allowed_codes:
                                        continue
                                    if code != image.get("drug_N") or code != PurePosixPath(entry).parent.name:
                                        skipped["코드 불일치"] += 1
                                        continue
                                    add(code, image.get("dl_name"))
                            except (ValueError, KeyError, TypeError, AttributeError):
                                skipped["잘못된 라벨"] += 1
            else:
                skipped["지원하지 않는 형식"] += 1
        except (OSError, ValueError, KeyError, TypeError, AttributeError, tarfile.TarError, zipfile.BadZipFile):
            LOGGER.warning("품목명 메타데이터 읽기 실패: %s", path.name)
            skipped["읽기 실패"] += 1

    names = {code: next(iter(values)) for code, values in candidates.items() if len(values) == 1}
    conflicts = sorted(code for code, values in candidates.items() if len(values) > 1)
    LOGGER.info("품목명 매핑: %d/%d종, 이름 충돌 %d종 제외, 제외 기록 %s",
                len(names), len(allowed_codes), len(conflicts), dict(skipped))
    return names
