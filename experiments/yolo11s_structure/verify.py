"""저장된 클래스별 AP, 추론 시간과 환경 변화표를 검증한다. Python 표준 라이브러리만 사용한다."""
import csv
import json
from math import isclose, isfinite
from pathlib import Path
from statistics import mean, median, quantiles

DATA = Path(__file__).resolve().parent / "results"


def read_csv(name):
    with (DATA / name).open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def equal(x, y):
    assert isclose(float(x), float(y), abs_tol=1e-9), (x, y)


def check():
    plan = json.loads((DATA / "protocol.json").read_text(encoding="utf8"))
    protocol = plan["comparison"]
    comparison = read_csv("comparison.csv")
    view = read_csv("presentation_table.csv")
    times = read_csv("timing.csv")
    assert len(times) == 900 and len(comparison) == len(view) == 3
    assert [r["model"] for r in comparison] == ["base", "backbone8", "neck22"]
    baseline = comparison[0]
    assert baseline["sha256"] == plan["base_sha256"]
    expected = {(str(i+1), str(j+1)) for i in range(protocol["rounds"])
                for j in range(protocol["iterations_per_round"])}
    ref = None
    for row, short in zip(comparison, view, strict=True):
        key = row["model"]
        # 세 모델이 같은 정답 집합을 사용했는지 확인한다.
        classes = read_csv(key + "_classes.csv")
        counts = {r["code"]: int(r["boxes"]) for r in classes}
        if ref is None:
            ref = counts
        assert counts == ref and len(counts) == len(classes) == plan["classes"]
        assert sum(counts.values()) == plan["boxes"]
        for field in ("map75_95", "map95"):
            equal(mean(float(c[field]) for c in classes), row[field])
        # 전체 중앙값과 회차별 중앙값 범위를 별도로 계산한다.
        samples = [r for r in times if r["model"] == key]
        assert len(samples) == len(expected) == 300
        assert {(r["round"], r["rep"]) for r in samples} == expected
        ms = [float(r["ms"]) for r in samples]
        assert all(isfinite(x) and x > 0 for x in ms)
        mids = [median(float(r["ms"]) for r in samples if r["round"] == str(i)) for i in range(1, 4)]
        equal(median(ms), row["median_ms"])
        equal(quantiles(ms, n=100, method="inclusive")[94], row["p95_ms"])
        equal(min(mids), row["min_round_ms"])
        equal(max(mids), row["max_round_ms"])
        equal(100*(1-int(row["parameters"])/int(baseline["parameters"])), row["param_reduction_pct"])
        assert (key, row["epoch"]) == (short["모델"], short["선택 에포크"])
        equal(round(float(row["map75_95"]), 5), short["mAP75-95"])
        equal(round(float(row["map95"]), 5), short["mAP95"])
        equal(row["parameters"],short["파라미터"])
        equal(round(median(ms),3),short["중앙값(ms/장)"])
        print(f"{key:10s}  mAP75-95 {float(row['map75_95']):.5f}  {median(ms):.3f} ms/장")
    conditions = read_csv("robustness.csv")
    assert [r["condition"] for r in conditions] == plan["conditions"]["conditions"]
    equal(conditions[0]["map75_95"], baseline["map75_95"])
    for row in conditions:
        assert int(row["images"]) == plan["validation"] and int(row["boxes"]) == plan["boxes"]
        equal(1-int(row["misses"])/plan["boxes"],row["recall_at_025"])
        equal((float(row["map75_95"])-float(baseline["map75_95"]))*100,row["delta_pp"])
        print(f"{row['condition']:12s}  mAP75-95 {float(row['map75_95']):.5f}  {float(row['delta_pp']):+.2f}%p")
    print("118종 × 3개 모델, 추론 시간 900건, 입력 조건 5개 대조 완료")


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("검사에는 Python 최적화 옵션을 끄세요.")
    check()
