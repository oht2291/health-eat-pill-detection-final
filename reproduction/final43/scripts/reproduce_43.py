"""저장된 예측만 결합. 가중치, 이미지, torch가 필요 없다."""
import argparse
import csv
import hashlib
from collections import defaultdict
from pathlib import Path
from .config import EXPECTED, IMAGES, ROWS, RAW, REF, TEST_SIZE
from .ensemble import encode, fuse


def load(name, count):
    rows = defaultdict(list)
    with (RAW / (name + '.csv')).open(encoding='utf-8-sig', newline='') as f:
        for r in csv.DictReader(f):
            rows[int(r['image_id'])].append((int(r['category_id']), float(r['score']),
                                            tuple(float(r[k]) for k in ('x1','y1','x2','y2'))))
    if sum(map(len, rows.values())) != count:
        raise ValueError(f'{name} 행 수 확인 필요')
    for v in rows.values():
        v.sort(key=lambda r: -r[1])
    return rows


def reproduce():
    y = load('yolo_test_used', 3230)
    h = load('h2_test_raw', 6651)
    rt = load('rt31_test_ge025', 3335)
    if len(y) != IMAGES or y.keys() != h.keys() or not set(rt) <= set(y):
        raise ValueError('이미지 ID 불일치')
    payload = encode({i: fuse(y[i], h[i], rt[i], TEST_SIZE) for i in sorted(y)})
    digest = hashlib.sha256(payload).hexdigest()
    if digest != EXPECTED or payload != REF.read_bytes() or len(payload.splitlines()) != ROWS+1:
        raise ValueError(f'원본 대조 실패. SHA-256 {digest}')
    print(f'43번 원본 완전 일치 | {IMAGES}장 · {ROWS:,}행 | {digest}')
    return payload


def save_new(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists() and path.read_bytes() == data:
        print('동일한 파일이 있어 유지합니다.', path)
        return
    with path.open('xb') as f:
        f.write(data)
    print('저장', path)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--out', type=Path, help='생략하면 메모리에서만 대조')
    args = p.parse_args()
    result = reproduce()
    if args.out:
        save_new(args.out, result)
