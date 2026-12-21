# june/make_rtdetr_subset.py — RT-DETR용 약 4,000장 학습 목록 (seed 0)
import random, yaml
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
D = ROOT / "data/processed/aihub118_june"
imgs = sorted((D / "images/train").iterdir())
comp = {p.name for p in (ROOT / "data/processed/team_baseline_yolo/images/train").iterdir()}
random.seed(0)

by_cls = defaultdict(list)
for p in imgs:
    for line in (D / "labels/train" / f"{p.stem}.txt").read_text().splitlines():
        if line.strip():
            by_cls[line.split()[0]].append(p)

pick = {p for p in imgs if p.name in comp}                  # 대회 train 전부
for c, ps in sorted(by_cls.items()):                        # 클래스마다 최소 30장
    pick.update(random.sample(ps, min(30, len(ps))))
rest = sorted(set(imgs) - pick)
pick.update(random.sample(rest, max(0, 4000 - len(pick))))  # 나머지 무작위

out = D / "train_4k.txt"
out.write_text("\n".join(str(p) for p in sorted(pick)) + "\n")
cfg = yaml.safe_load(open(D / "data.yaml"))
cfg["train"] = str(out)
yaml.safe_dump(cfg, open(D / "data_rtdetr_4k.yaml", "w"), allow_unicode=True, sort_keys=False)

n_cls = len({c for c, ps in by_cls.items() if set(ps) & pick})
print(f"학습 {len(pick)}장 (대회 {sum(p.name in comp for p in pick)}장) · 클래스 {n_cls}/{len(cfg['names'])}종")
