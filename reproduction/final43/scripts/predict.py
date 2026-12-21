"""사진 경로, PIL 또는 RGB uint8 배열을 받는 팀 제출 43번 추론기."""
import csv
import json
import os
import sys
import threading
from pathlib import Path

# 가중치를 자동으로 받거나 런타임에 패키지를 설치하지 않는다.
os.environ.setdefault("YOLO_CONFIG_DIR", str(Path(sys.prefix) / "ultralytics-config"))
os.environ["YOLO_OFFLINE"] = "true"
os.environ["YOLO_AUTOINSTALL"] = "false"
import numpy as np
import torch
from PIL import Image, ImageOps, ImageDraw
from torchvision.models import detection
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
from ultralytics import RTDETR, YOLO

from .config import MODELS, IMAGE_SIZE, MIN_SCORE, YOLO_IOU
from .ensemble import average_yolo, fuse


def rgb(source):
    if isinstance(source, (str, Path)):
        with Image.open(source) as im:
            return ImageOps.exif_transpose(im).convert('RGB')
    if isinstance(source, Image.Image):
        return ImageOps.exif_transpose(source).convert('RGB')
    if isinstance(source, np.ndarray) and source.dtype == np.uint8 and source.ndim == 3 and source.shape[2] == 3:
        return Image.fromarray(source)
    raise TypeError('사진 경로, PIL 이미지 또는 RGB uint8 배열을 넣어 주세요.')


def draw(source, rows):
    # 원본은 변경하지 않는다. 영문 코드만 사용해 운영체제 글꼴에 의존하지 않는다.
    pic = rgb(source).copy()
    pen = ImageDraw.Draw(pic)
    for r in rows:
        x, y, w, h = r['bbox']
        pen.rectangle((x, y, x+w, y+h), outline='#12e4c6', width=3)
        label = f"{r['code']}  {r['score']:.3f}"
        yy = max(0, y-21)
        xx = max(0, min(x, pic.width-152))
        pen.rectangle((xx, yy, xx+151, yy+21), fill='#103b45')
        pen.text((xx+3, yy+2), label, fill='white', font_size=15)
    return pic


def select_device(request):
    if request == 'auto':
        return 'cuda:0' if torch.cuda.is_available() else ('mps' if torch.backends.mps.is_available() else 'cpu')
    if request in ('cuda', 'cuda:0') and torch.cuda.is_available():
        return 'cuda:0'
    if request == 'cpu' or (request == 'mps' and torch.backends.mps.is_available()):
        return request
    raise RuntimeError(f'{request} 장치를 사용할 수 없습니다. cpu를 지정해 주세요.')


class PillDetector:
    """한 번 로드한 뒤 재사용한다. Gradio에서 동시에 요청해도 모델 접근은 직렬화한다."""
    def __init__(self, device='auto', models=MODELS):
        self.lock = threading.Lock()
        self.device = select_device(device)
        folder = Path(models)
        paths = [folder / n for n in ['yolo11s_e24.pt', 'yolo11s_e33.pt', 'rtdetr_l_e31.pt',
                                        'faster_rcnn_h2.pt', 'class_map.csv', 'h2_classes.json']]
        for p in paths:
            if not p.is_file():
                raise FileNotFoundError(p)
        with paths[4].open(encoding='utf-8-sig') as f:
            self.codes = {int(r['yolo_index']): int(r['source_numeric_code']) for r in csv.DictReader(f)}
        h = json.loads(paths[5].read_text(encoding='utf-8-sig'))
        self.hcodes = dict(enumerate(h['team'] + h['extra'], 1))
        if (set(self.codes) != set(range(118)) or len(set(self.codes.values())) != 118
            or len(self.hcodes) != 115 or len(set(self.hcodes.values())) != 115
            or not set(self.hcodes.values()) <= set(self.codes.values())):
            raise ValueError('118종 또는 H2의 115종 매핑 오류')
        self.y24, self.y33 = YOLO(str(paths[0])), YOLO(str(paths[1]))
        self.rt = RTDETR(str(paths[2]))
        names = {k: f'K-{v:06d}' for k, v in self.codes.items()}
        for model in (self.y24, self.y33, self.rt):
            if model.names != names:
                raise ValueError('가중치와 class_map.csv의 클래스 순서가 다릅니다.')
        # H2는 별도 115종 매핑을 사용하며 0은 배경이다.
        self.h2 = detection.fasterrcnn_mobilenet_v3_large_fpn(weights=None, weights_backbone=None)
        heads = self.h2.roi_heads
        heads.box_predictor = FastRCNNPredictor(heads.box_predictor.cls_score.in_features, 116)
        self.h2.load_state_dict(torch.load(paths[3], map_location='cpu', weights_only=True))
        heads.score_thresh, heads.detections_per_img = MIN_SCORE, 100
        self.h2.to(self.device).eval()

    def sync(self):
        if self.device.startswith('cuda'):
            torch.cuda.synchronize()
        elif self.device == 'mps':
            torch.mps.synchronize()

    @staticmethod
    def _box(b, size):
        x, y, u, v = b
        w, h = size
        b = max(x, 0.), max(y, 0.), min(u, w), min(v, h)
        return b if b[2] > b[0] and b[3] > b[1] else None

    def _ultra(self, model, arrays):
        opts = dict(imgsz=IMAGE_SIZE, conf=MIN_SCORE, max_det=300, device=self.device,
                    stream=True, verbose=False, save=False, augment=False)
        if model is not self.rt:
            opts.update(iou=YOLO_IOU, agnostic_nms=False)
        out = []
        for arr, res in zip(arrays, model.predict(source=arrays, **opts), strict=True):
            if tuple(res.orig_shape) != arr.shape[:2]:
                raise ValueError('입력 크기 불일치')
            rows = []
            for x, y, u, v, s, k in res.boxes.data.cpu().tolist():
                b = self._box((x, y, u, v), (arr.shape[1], arr.shape[0]))
                if b and 0 <= s <= 1:
                    rows.append((self.codes[int(k)], s, b))
            out.append(sorted(rows, key=lambda r: -r[1]))
        return out

    def _faster(self, im):
        # torchvision의 자체 resize를 사용한다. YOLO·RT 입력과 달리 RGB 0~1이다.
        image = torch.from_numpy(np.array(im)).permute(2, 0, 1).float()/255.
        out = self.h2([image.to(self.device)])[0]
        rows = []
        for box, s, k in zip(*(out[key].cpu().tolist() for key in ('boxes','scores','labels')), strict=True):
            b = self._box(box, im.size)
            if b and k in self.hcodes:
                rows.append((self.hcodes[k], s, b))
        return rows

    @torch.inference_mode()
    def batch(self, sources, *, competition=False, threshold=.25):
        if not 0 <= threshold <= 1:
            raise ValueError('신뢰도는 0~1이어야 합니다.')
        ims = [rgb(src) for src in sources]
        if not ims:
            return []
        arrays = [np.ascontiguousarray(np.asarray(im)[:,:,::-1]) for im in ims]
        with self.lock:
            a, b, rt = [self._ultra(m, arrays) for m in (self.y33, self.y24, self.rt)]
            answers = []
            for im, e33, e24, aux in zip(ims, a, b, rt, strict=True):
                yolo = average_yolo(e33, e24, competition)
                rows = fuse(yolo, self._faster(im), aux, im.size, fallback=competition)
                answers.append([dict(category_id=c, code=f'K-{c:06d}', score=s, bbox=box)
                                for c,s,box in rows if competition or s >= threshold])
            return answers

    def predict(self, image, threshold=.25):
        return self.batch([image], threshold=threshold)[0]
