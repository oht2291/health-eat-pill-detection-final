"""팀 제출 43번 = 재호 63번 노트북. 폴더를 통째로 옮겨도 되는 상대 경로."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MODELS = ROOT / 'models'
RAW = ROOT / 'ensemble_raw'
REF = ROOT / 'reference/submission_63_yolo_h2_rt31_box10_decimal.csv'
EXPECTED = '81f77ffe1bc67a4a316bf267fe64d4dbad1ed07058183053dffb2af252e4c16c'
IMAGES, ROWS = 842, 4305
TEST_SIZE = (976, 1280)  # width, height. 대회 사진 842장 전체의 PNG 헤더에서 확인
IMAGE_SIZE, BATCH = 640, 4
MIN_SCORE, YOLO_MIN, YOLO_IOU = .001, .25, .70
WBF_WEIGHTS, WBF_IOU = (2., 1.), .55
RT_MIN, RT_NMS, SHARE, PAIR_IOU = .25, .70, .10, .75
FIELDS = 'annotation_id image_id category_id bbox_x bbox_y bbox_w bbox_h score'.split()
