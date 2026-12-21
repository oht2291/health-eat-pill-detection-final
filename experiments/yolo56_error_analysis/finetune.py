"""노트북의 독립적인 추가 학습 호출을 정리한 함수. 가져오거나 직접 실행해도 학습하지 않는다."""

from pathlib import Path

RUNS = {
    "vs1": ("with_vs1_epoch49_ft", (10, 30)),
    "ts1": ("with_vs1_ts1_epoch49_seed42", (10,)),
    "blur": ("with_vs1_ts1_blur200_epoch49_ft", (10, 30, 40)),
}


def finetune(dataset: str, epochs: int, data: Path, weights: Path, project: Path):
    """호출 시 학습을 시작한다. 매번 동일한 epoch49.pt에서 출발한다."""
    prefix, durations = RUNS[dataset]
    if epochs not in durations or weights.name != "epoch49.pt":
        raise ValueError("실험 조건과 초기 가중치를 확인하세요.")
    if not weights.is_file() or not data.is_file():
        raise FileNotFoundError("초기 가중치와 데이터 YAML이 필요합니다.")
    name = prefix if dataset == "ts1" else f"{prefix}{epochs}"
    if (project / name).exists():
        raise FileExistsError(project / name)

    import yaml
    from ultralytics import YOLO

    settings = Path(__file__).with_name("train_settings.yaml")
    options = yaml.safe_load(settings.read_text(encoding="utf-8"))
    return YOLO(str(weights.resolve())).train(
        data=str(data.resolve()),
        project=str(project.resolve()),
        name=name,
        device=0,
        epochs=epochs,
        resume=False,
        exist_ok=False,
        **options,
    )
