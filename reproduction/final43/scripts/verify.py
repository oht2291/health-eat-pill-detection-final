"""표준 라이브러리로 원본과 대조. 재추론 시 행 순서와 ID가 달라도 박스 차이를 확인한다."""
import argparse
import csv
import hashlib
from collections import defaultdict
from pathlib import Path
from .config import EXPECTED, REF, ROOT, FIELDS, TEST_SIZE, IMAGES, ROWS
from .ensemble import iou


def sha(path):
    with Path(path).open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def integrity(all_files=False):
    n = 0
    for line in (ROOT/'SHA256SUMS.txt').read_text(encoding='utf-8').splitlines():
        digest, rel = line.split('  ', 1)
        # 실행 후 노트북을 저장해도 모델과 원본 예측 검사는 계속 가능해야 한다.
        if not all_files and not rel.startswith(('reference/', 'models/', 'ensemble_raw/')):
            continue
        p = (ROOT/rel).resolve()
        if not p.is_relative_to(ROOT) or sha(p) != digest:
            raise ValueError(f'파일 불일치 {rel}')
        n += 1
    if not n or sha(REF) != EXPECTED:
        raise ValueError('원본 CSV 해시 확인 필요')
    print(f'검사한 {n}개 파일 SHA-256 일치')


def read(path):
    data, ids = defaultdict(list), set()
    width, height = TEST_SIZE
    with Path(path).open(encoding='utf-8-sig', newline='') as f:
        reader = csv.DictReader(f)
        if reader.fieldnames != FIELDS:
            raise ValueError(f'열 순서가 다릅니다. {path}')
        for row in reader:
            a, i, c = (int(row[k]) for k in FIELDS[:3])
            x, y, w, h, score = (float(row[k]) for k in FIELDS[3:])
            if (a in ids or None in row or not (0 <= score <= 1 and 0 <= x < x+w <= width+.0001
                                               and 0 <= y < y+h <= height+.0001)):
                raise ValueError(f'잘못된 행 {reader.line_num}')
            ids.add(a)
            data[i, c].append(((x, y, x+w, y+h), score))
    return data


def pair(left, right):
    # 같은 사진·클래스끼리 IoU가 큰 순으로 일대일 연결. 0.50은 대응을 위한 하한이다.
    pairs = sorted((-iou(a,b),j,k) for j,(a,_) in enumerate(left) for k,(b,_) in enumerate(right))
    used, taken = set(), set()
    for neg, j, k in pairs:
        if neg <= -.5 and j not in used and k not in taken:
            used.add(j)
            taken.add(k)
            yield left[j], right[k]


def compare(path, subset=None):
    if sha(REF) != EXPECTED:
        raise ValueError('기준 제출 파일을 확인하세요.')
    true, actual = read(REF), read(path)
    if subset is not None:
        true = {k: v for k,v in true.items() if k[0] in subset}
    n, m = [sum(map(len, rows.values())) for rows in (true, actual)]
    images = {i for i,c in true}
    if not n or (subset is None and (len(images), n) != (IMAGES, ROWS)):
        raise ValueError('비교할 이미지가 없습니다.')
    errors, scores, mismatches = [], [], set()
    for key in sorted(true.keys() | actual.keys()):
        l, r = true.get(key, []), actual.get(key, [])
        matches = list(pair(l, r))
        if len(matches) != len(l) or len(matches) != len(r):
            mismatches.add(key[0])
        for (b,s),(a,t) in matches:
            errors.append(round(max(abs(x-y) for x,y in zip(a,b)), 6))
            scores.append(round(abs(s-t), 6))
    matched = len(errors)
    return dict(images=len(images), reference=n, predicted=m, matched=matched,
                missing=n-matched, extra=m-matched, unmatched_images=sorted(mismatches),
                max_edge_px=max(errors,default=None), max_score_delta=max(scores,default=None),
                edges_ge_1px=sum(e >= 1 for e in errors),
                proposed_box_check=(matched == n == m and max(errors) < 1),
                exact_file=(sha(path) == EXPECTED) if subset is None else None)


if __name__ == '__main__':
    import json
    p = argparse.ArgumentParser()
    p.add_argument('--csv', type=Path)
    p.add_argument('--all', action='store_true', help='압축 해제 직후 소스와 노트북까지 대조')
    args = p.parse_args()
    if args.csv:
        print(json.dumps(compare(args.csv), ensure_ascii=False, indent=2))
    else:
        integrity(args.all)
