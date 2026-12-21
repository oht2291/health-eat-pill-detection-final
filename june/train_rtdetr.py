# june/train_rtdetr.py — RT-DETR-L 118종, MPS, 4,000장, 밤새 학습
from pathlib import Path
from ultralytics import RTDETR

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data/processed/aihub118_june/data_rtdetr_4k.yaml"
EPOCHS, BATCH = 35, 8

RTDETR("rtdetr-l.pt").train(
    data=str(DATA), imgsz=640, epochs=EPOCHS, batch=BATCH, device="mps",
    optimizer="AdamW", lr0=0.0001,          # RT-DETR 공식 설정 (auto가 고른 값과 거의 같음)
    fliplr=0.0, val=False, save_period=1, seed=0,
    project=str(ROOT / "data/runs"), name="june_rtdetr_l_118", exist_ok=False,
)
