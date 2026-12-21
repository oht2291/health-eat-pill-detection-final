"""모든 입력은 (원래 약 코드, 신뢰도, 원본 픽셀 xyxy). 한 장씩 합친다."""
import csv
import io
from .config import (MIN_SCORE, YOLO_MIN, YOLO_IOU, WBF_IOU, WBF_WEIGHTS,
                     SHARE, RT_MIN, RT_NMS, PAIR_IOU, FIELDS)


def iou(a, b):
    iw = max(0., min(a[2], b[2]) - max(a[0], b[0]))
    ih = max(0., min(a[3], b[3]) - max(a[1], b[1]))
    area = lambda z: (z[2] - z[0]) * (z[3] - z[1])
    return iw * ih / (area(a) + area(b) - iw * ih)


def yolo_b(rows, fallback):
    # 모델 자체의 클래스별 NMS 뒤에 적용한다. 사진 시연에서는 강제 검출을 하지 않는다.
    rows = sorted(rows, key=lambda r: -r[1])
    kept = []
    for r in rows:
        if r[1] < YOLO_MIN:
            break
        if not any(iou(r[2], k[2]) > YOLO_IOU for k in kept):
            kept.append(r)
        if len(kept) == 4:
            break
    return kept or (rows[:1] if fallback else [])


def average_yolo(e33, e24, fallback):
    # E33의 클래스, 점수, 개수를 유지한다. IoU가 큰 짝부터 한 번씩 사용한다.
    a, b = [yolo_b(rows, fallback) for rows in (e33, e24)]
    pairs = [(-iou(r[2], s[2]), i, j) for i, r in enumerate(a) for j, s in enumerate(b)
             if r[0] == s[0] and s[1] >= YOLO_MIN]
    out, used_a, used_b = list(a), set(), set()
    for neg, i, j in sorted(pairs):
        if -neg >= PAIR_IOU and i not in used_a and j not in used_b:
            out[i] = (*a[i][:2], tuple((x+y)/2 for x, y in zip(a[i][2], b[j][2])))
            used_a.add(i)
            used_b.add(j)
    return out


def wbf(yolo, h2, fallback):
    # 팀 reproduce_yh.py와 같은 순서. 중간에 정수로 반올림하지 않는다.
    pool = [(c, s*w, b) for rows, w in zip((yolo, h2), WBF_WEIGHTS)
            for c, s, b in rows if s >= MIN_SCORE]
    groups = []
    for c, score, box in sorted(pool, key=lambda x: -x[1]):
        best, threshold = None, WBF_IOU
        for g in groups:
            if g[0] == c and (v := iou(box, g[2])) >= threshold:
                best, threshold = g, v
        if best is None:
            groups.append([c, [(score, box)], box])
        else:
            best[1].append((score, box))
            total = sum(s for s, _ in best[1])
            best[2] = tuple(sum(s*z[j] for s, z in best[1])/total for j in range(4))
    rows = [(c, min(1., sum(s for s, _ in members)/sum(WBF_WEIGHTS)), b)
            for c, members, b in groups]
    rows.sort(key=lambda x: -x[1])
    return [r for r in rows if r[1] >= MIN_SCORE] or (rows[:1] if fallback else [])


def fuse(yolo, h2, rt, size, fallback=True):
    """63번 방식. RT는 위치만 보정한다. 결과는 (code, score, xywh)."""
    width, height = size
    kept = []
    for c, s, b in sorted(rt, key=lambda x: -x[1]):
        if s >= RT_MIN and not any(k == c and iou(z, b) >= RT_NMS for k, _, z in kept):
            kept.append((c, s, b))
    out, used = [], set()
    for c, s, box in wbf(yolo, h2, fallback):
        match, j = max(((iou(box, z), j) for j, (k, _, z) in enumerate(kept)
                        if c == k and j not in used), key=lambda v: v[0], default=(0., None))
        if match >= PAIR_IOU:
            used.add(j)
            box = tuple(x + SHARE*(y-x) for x, y in zip(box, kept[j][2]))
        x, y, u, v = box
        x, y, w, h = [round(t, 2) for t in (x, y, u-x, v-y)]
        x, y = max(x, 0), max(y, 0)
        w, h = min(w, width-x), min(h, height-y)
        if w > 0 and h > 0:
            out.append((c, round(s, 4), (x, y, round(x+w-x, 2), round(y+h-y, 2))))
    return out


def encode(by_id):
    """대회 제출 순서와 개행을 고정한다. 네트워크 전송은 없다."""
    buf = io.StringIO(newline='')
    writer = csv.writer(buf, lineterminator='\r\n')
    writer.writerow(FIELDS)
    n = 0
    for i in sorted(by_id):
        for c, s, box in by_id[i]:
            n += 1
            writer.writerow([n, i, c, *box, s])
    return buf.getvalue().encode('utf-8')
