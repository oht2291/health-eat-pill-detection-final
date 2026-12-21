"""폴더 추론. 대회 모드는 원본 대조, 사진 모드는 빈 결과를 포함한 사진별 기록을 남긴다."""
from pathlib import Path
import argparse
import csv
import json
import platform
import time
from datetime import datetime
from importlib.metadata import version
from .config import IMAGES, TEST_SIZE, REF, BATCH, ROOT
from .ensemble import encode
from .verify import compare, read


def run(images, *, competition=False, threshold=.25, device='auto', visualize=False,
        batch=None, limit=None, output=None, detector=None):
    from .predict import PillDetector, draw, rgb
    images = Path(images)
    if not images.is_dir():
        raise FileNotFoundError(f'입력 폴더를 확인하세요. {images}')
    paths = sorted(p for p in images.iterdir() if p.is_file() and p.suffix.lower() in
                   (('.png',) if competition else ('.png','.jpg','.jpeg','.webp','.bmp')))
    if not paths:
        raise ValueError('처리할 사진이 없습니다.')
    if competition:
        # 대회 ID는 연속 번호가 아니다. 842장 전체 목록과 원본 ID가 같은지 확인한다.
        paths.sort(key=lambda p: int(p.stem))
        ids = {int(p.stem) for p in paths}
        if len(paths) != IMAGES or ids != {i for i,c in read(REF)}:
            raise ValueError('원본 test_images PNG 842장과 파일명 확인 필요')
    if limit is not None:
        if limit < 1:
            raise ValueError('limit은 양수로 지정하세요.')
        paths = paths[:limit]
    if batch is None:
        batch = BATCH if competition else 1
    if batch < 1 or not 0 <= threshold <= 1:
        raise ValueError('배치 또는 표시 기준 확인 필요')
    start = time.perf_counter()
    model = detector if detector is not None else PillDetector(device)
    model.sync()
    elapsed = time.perf_counter() - start
    mode = 'test' if competition else 'photos'
    dest = Path(output or ROOT/'runs') / datetime.now().strftime(mode+'_%Y%m%d_%H%M%S_%f')
    dest.mkdir(parents=True, exist_ok=False)
    if visualize:
        (dest/'preview').mkdir()
    predictions, all_boxes, log = {}, [], []
    total_time = 0.
    for idx in range(0, len(paths), batch):
        chunk = paths[idx:idx+batch]
        ims = [rgb(p) for p in chunk]
        if competition and any(im.size != TEST_SIZE for im in ims):
            raise ValueError('대회 사진의 크기를 확인하세요.')
        model.sync()
        t0 = time.perf_counter()
        results = model.batch(ims, competition=competition, threshold=threshold)
        model.sync()
        dt = time.perf_counter()-t0
        total_time += dt
        for p, im, rows in zip(chunk, ims, results, strict=True):
            log.append((p.name, len(rows), max((r['score'] for r in rows), default=None),
                        len(chunk), round(dt*1000/len(chunk),3)))
            if competition:
                predictions[int(p.stem)] = [(r['category_id'],r['score'],r['bbox']) for r in rows]
            else:
                all_boxes.extend((p.name,r['code'],r['category_id'],*r['bbox'],r['score']) for r in rows)
            if visualize:
                draw(im, rows).save(dest/'preview'/(p.name+'.png'))
        if len(log)%100==0 or len(log)==len(paths):
            print(f'{mode} | {len(log)}/{len(paths)}', flush=True)
    if len(log) != len(paths):
        raise ValueError('처리 이미지 수 불일치')
    def save(name, fields, rows):
        with (dest/name).open('x', encoding='utf-8-sig', newline='') as f:
            writer = csv.writer(f)
            writer.writerow(fields.split())
            writer.writerows(rows)
    save('images.csv', 'file count max_score batch_size batch_ms_per_image', log)
    import torch
    summary = dict(mode=mode, device=model.device, batch=batch, precision='FP32', amp=False,
                   python=platform.python_version(), cuda_build=torch.version.cuda,
                   versions={n:version(n) for n in ['torch','torchvision','ultralytics','numpy','pillow']},
                   images=len(log), images_with_predictions=sum(r[1]>0 for r in log),
                   boxes=sum(r[1] for r in log), display_threshold=None if competition else threshold,
                   load_s=None if detector is not None else round(elapsed,3),
                   inference_s=round(total_time,3), mean_ms=round(total_time*1000/len(log),3))
    if competition:
        partial = len(log) < IMAGES
        path = dest / ('sample_only.csv' if partial else 'submission_43_reinferred.csv')
        path.write_bytes(encode(predictions))
        summary['comparison'] = compare(path, set(predictions) if partial else None)
    else:
        save('detections.csv', 'file code category_id bbox_x bbox_y bbox_w bbox_h score', all_boxes)
    (dest/'summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding='utf8')
    print('결과', dest)
    if competition:
        c = summary['comparison']
        print(f"박스 대응 {c['matched']}/{c['reference']} · 누락 {c['missing']} · 추가 {c['extra']} · 최대 경계 차이 {c['max_edge_px']}px")
    return dest


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--images', required=True, type=Path)
    p.add_argument('--device',default='auto',choices=['auto','cpu','cuda','mps'])
    p.add_argument('--competition', action='store_true')
    p.add_argument('--threshold', type=float, default=.25)
    p.add_argument('--visualize', action='store_true')
    p.add_argument('--batch', type=int)
    p.add_argument('--limit', type=int)
    p.add_argument('--output', type=Path)
    run(**vars(p.parse_args()))
