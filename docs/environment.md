# 팀 공통 개발 환경 설정 (Windows · Mac)

팀원마다 OS와 라이브러리 버전이 다르면, 같은 코드라도 에러가 나거나 결과가 달라질 수 있다.
아래 순서대로 하면 Windows와 Mac에서 같은 버전으로 맞출 수 있다.

## 팀 기준

| 항목 | 버전 |
|---|---|
| Python | **3.11** |
| torch / torchvision | **2.14.1 / 0.29.1** |
| 나머지 라이브러리 | `requirements.txt` |
| conda 환경 이름 | **`pill`** |

- Mac은 **macOS 14(Sonoma) 이상**이어야 한다. PyTorch가 macOS 13 이하를 지원하지 않는다.
- 학습 장치는 코드가 자동으로 고른다: NVIDIA GPU(`cuda`) → Mac GPU(`mps`) → CPU.

## 1단계. conda 환경 만들기 (모두 같음)

conda가 없으면 [Miniconda](https://www.anaconda.com/download/success)를 먼저 설치한다.
Mac은 **Apple Silicon(arm64)용**을 받아야 한다 (Intel용을 받으면 GPU를 못 쓴다).

```bash
conda create -n pill python=3.11 -y
conda activate pill
```

- Windows는 **Anaconda Prompt**, Mac은 **터미널**에서 실행한다.
- 이후 모든 명령은 `conda activate pill` 상태에서 실행한다. 터미널 맨 앞에 `(pill)`이 보이면 된다.

## 2단계. PyTorch 설치 (OS마다 다름)

내 컴퓨터에 맞는 **한 가지만** 실행한다.

**A. Windows + NVIDIA 그래픽카드**
```bash
pip install torch==2.14.1 torchvision==0.29.1 --index-url https://download.pytorch.org/whl/cu126
```
- NVIDIA 그래픽카드가 있는지 모르겠으면 명령창에 `nvidia-smi`를 입력해 본다. 그래픽카드 이름이 표로 나오면 A, 에러가 나면 B다.
- `nvidia-smi` 표 오른쪽 위의 `CUDA Version`이 12.6보다 낮으면 그래픽카드 드라이버를 최신으로 업데이트한다.

**B. Windows, NVIDIA 그래픽카드 없음**
```bash
pip install torch==2.14.1 torchvision==0.29.1 --index-url https://download.pytorch.org/whl/cpu
```
- CPU로만 학습해서 매우 느리다. 학습은 GPU가 있는 팀원이나 Colab·Kaggle 노트북을 이용하는 것이 낫다.

**C. Mac (M1/M2/M3)**
```bash
pip install torch==2.14.1 torchvision==0.29.1
```

## 3단계. 나머지 라이브러리 (모두 같음)

저장소 루트(`health-eat-pill-detection/`)에서 실행한다.

```bash
pip install -r requirements.txt
```

## 4단계. 확인 (모두 같음)

```bash
python scripts/check_env.py
```

정상이면 마지막 줄이 이렇게 나온다.
```
요약: Windows AMD64 | Python 3.11.x | 장치 cuda | 팀 기준과 같음 ✅
요약: Darwin arm64 | Python 3.11.x | 장치 mps | 팀 기준과 같음 ✅
```
**이 '요약' 줄을 팀 채널에 공유한다.** ❌가 있으면 그 항목만 다시 설치하면 된다.
데이터 폴더(⚠️)는 `docs/team-baseline.md`대로 Kaggle 데이터를 넣고 `python scripts/setup_team.py`를 실행하면 채워진다.

## 5단계. VS Code에서 이 환경 쓰기

1. `Ctrl+Shift+P`(Mac은 `Cmd+Shift+P`) → **Python: Select Interpreter** → `pill` 선택
2. 노트북(.ipynb)은 오른쪽 위 **커널 선택** → `pill` 선택

## 자주 생기는 문제

| 증상 | 원인과 해결 |
|---|---|
| `check_env.py`에서 장치가 `cpu` (Windows, NVIDIA 있음) | CPU용 torch가 설치됨 → `pip uninstall torch torchvision -y` 후 2단계 A 다시 실행 |
| Mac에서 장치가 `cpu` | Intel용 conda를 설치했거나 macOS 13 이하 → `python -c "import platform; print(platform.machine())"`가 `arm64`인지 확인 |
| `No module named ...` | `(pill)` 환경이 아닌 곳에서 실행함 → `conda activate pill` 후 다시 실행. VS Code는 5단계 확인 |
| 이미 다른 버전이 깔린 환경이 있음 | 기존 환경은 그대로 두고 1단계부터 `pill` 환경을 새로 만들면 된다 |

## 버전을 바꾸고 싶을 때

새 라이브러리가 필요하거나 버전을 올려야 하면, 혼자 바꾸지 말고 **`requirements.txt`를 고치는 PR**을 올려서 팀이 함께 맞춘다.
Windows와 Mac에서 모두 설치되는 버전인지 확인한 뒤 올린다 (예: opencv 5.1은 macOS 15 이상만 지원).
