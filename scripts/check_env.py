"""내 컴퓨터 환경이 팀 기준과 같은지 확인한다.

실행 (저장소 루트):
    python scripts/check_env.py

확인하는 것
1. Python 버전 (팀 기준 3.11)
2. 라이브러리 버전: requirements.txt + torch/torchvision 팀 기준과 비교
3. 학습 장치: NVIDIA GPU(cuda) / Mac GPU(mps) / CPU 중 무엇을 쓰는지, 실제로 계산이 되는지
4. 데이터 폴더: Kaggle 원본과 팀 공통 데이터(setup_team.py 결과)가 있는지

맨 아래 '요약' 줄을 팀 채널에 붙여 넣으면 서로 비교하기 쉽다.
라이브러리가 하나도 없어도 실행되도록 표준 라이브러리만으로 시작한다.
"""

import platform
import re
import sys
from importlib import metadata
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PYTHON = (3, 11)
TORCH = {"torch": "2.14.1", "torchvision": "0.29.1"}

problems = []


def mark(ok, warn=False):
    return "✅" if ok else ("⚠️" if warn else "❌")


def expected_versions():
    wanted = dict(TORCH)
    for line in (ROOT / "requirements.txt").read_text(encoding="utf-8").splitlines():
        match = re.match(r"\s*([A-Za-z0-9_.\-]+)==([^\s#]+)", line)
        if match:
            wanted[match.group(1)] = match.group(2)
    return wanted


def check_python():
    print("[1] Python")
    current = sys.version_info[:2]
    ok = current == PYTHON
    print(f"  {mark(ok)} {platform.python_version()} (팀 기준 {PYTHON[0]}.{PYTHON[1]})  실행 파일: {sys.executable}")
    if not ok:
        problems.append(f"Python {current[0]}.{current[1]} (기준 {PYTHON[0]}.{PYTHON[1]})")


def check_packages():
    print("[2] 라이브러리")
    for name, want in expected_versions().items():
        try:
            have = metadata.version(name)
        except metadata.PackageNotFoundError:
            print(f"  ❌ {name}: 설치 안 됨 (기준 {want})")
            problems.append(f"{name} 없음")
            continue
        base = have.split("+")[0]           # 2.14.1+cu126 → 2.14.1
        ok = base == want
        print(f"  {mark(ok)} {name}: {have}" + ("" if ok else f" (기준 {want})"))
        if not ok:
            problems.append(f"{name} {have}≠{want}")


def check_device():
    print("[3] 학습 장치")
    try:
        import torch
    except ImportError:
        print("  ❌ torch가 없어 확인할 수 없음")
        return "없음"
    if torch.cuda.is_available():
        device, name = "cuda", torch.cuda.get_device_name(0)
    elif torch.backends.mps.is_available():
        device, name = "mps", "Apple GPU"
    else:
        device, name = "cpu", platform.processor() or "CPU"
    try:
        x = torch.rand(256, 256, device=device)
        float((x @ x).sum())                 # 실제로 계산이 되는지
        ok = True
    except Exception as error:               # noqa: BLE001  장치 오류 메시지를 그대로 보여 준다
        ok = False
        print(f"  ❌ {device} 계산 실패: {error}")
        problems.append(f"{device} 계산 실패")
    print(f"  {mark(ok, warn=device == 'cpu')} {device} ({name})")
    if device == "cpu":
        print("     GPU를 못 찾았습니다. 학습이 매우 느립니다. NVIDIA 그래픽카드가 있다면 docs/environment.md 2단계를 확인하세요.")
    if device == "cuda":
        print(f"     torch가 쓰는 CUDA {torch.version.cuda}")
    return device


def check_data():
    print("[4] 데이터 폴더")
    folders = {
        "Kaggle train 사진": ROOT / "data/raw/train_images",
        "Kaggle test 사진": ROOT / "data/raw/test_images",
        "팀 공통 데이터 (setup_team.py)": ROOT / "data/processed/team_baseline",
    }
    for label, path in folders.items():
        count = sum(1 for _ in path.iterdir()) if path.is_dir() else 0
        ok = count > 0
        print(f"  {mark(ok, warn=True)} {label}: {count}개" + ("" if ok else f"  ← {path.relative_to(ROOT)} 없음"))


def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")   # Windows 터미널에서 한글·기호가 깨지지 않게
    print(f"OS: {platform.system()} {platform.release()} ({platform.machine()})\n")
    check_python()
    check_packages()
    device = check_device()
    check_data()
    print("\n요약:", f"{platform.system()} {platform.machine()} | Python {platform.python_version()} |",
          f"장치 {device} |", "팀 기준과 같음 ✅" if not problems else "다른 점: " + ", ".join(problems))


if __name__ == "__main__":
    main()
