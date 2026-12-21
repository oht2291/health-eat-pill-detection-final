# Faster R-CNN + AI Hub 외부 데이터 실험

Faster R-CNN(MobileNetV3-FPN)을 팀 공통 데이터와 AI Hub 경구약제 데이터로 학습하는 방법이다.
실험 배경과 분석은 이슈 #25에 정리했다.

## 결과 요약

| 실험 | 학습 데이터 | 검증 mAP (44장) | Kaggle Public |
|---|---|---|---|
| A | 팀 train 180장 | 0.9632 | 0.66267 |
| B | + AI Hub 깨끗한 사진 310장 | 0.9553 | 0.70068 |
| B① | B와 같은 모델, 제출할 때 사진당 4개 제한 해제 | 0.9553 | 0.70693 |
| D | + 섞인 사진 1,895장 (56종이 아닌 알약을 지움), 라벨 위치 검사 | 0.9906 | 0.75221 |
| D2 | D와 같은 방법, 섞인 사진 4,871장 (`--target 250`) | 0.9921 | 0.75390 |
| **E** | **D + D2 예측을 WBF로 합침** (D2 가중치 2배, 재학습 없음) | 0.9934 | **0.75412** |
| H1 | 115종 (56종 + 추가 59종), AI Hub 사진 전부, test와 비슷한 사진 제외 (4,453장) | 0.9921 | 0.99733 |
| H2 | H1 + test와 비슷한 사진 포함 (7,301장) | 0.9934 | 0.99780 |
| **YH** | **YOLO11s 제출(#34, 0.99919) + H2를 WBF로 합침** (가중치 2:1, 재학습 없음) | - | **0.99948** |
| **YHH** | **YOLO11s 제출(#34) + H2 + H1을 WBF로 합침** (가중치 2:0.5:0.5, 재학습 없음) | - | **0.99957** |

- YH·YHH에 넣은 YOLO11s는 #34의 `submission_yolo11s_epoch24_epoch33_640_B_box_average.csv`(24·33번째 에포크 좌표 평균, Public 0.99919)다. 33번째 단독 제출도 같은 0.99919라서 파일 이름으로 구분한다.
- 모두 25 epoch, batch 4, lr 0.01, seed 42, 밝기·대비 증강만 사용했다.
- D2 학습은 RTX 3070 Ti 기준 234분 걸렸다. D2는 D보다 +0.0017, E는 D2보다 +0.0002로, 같은 모델로 데이터를 더 늘리거나 합치는 효과는 거의 다 나온 상태다.
- 검증 44장에는 56종 중 30종만 있다. 외부 데이터로 보충되는 희귀 알약은 검증에 거의 없으니 Kaggle 점수로 판단해야 한다.

## 1. 준비

### 1-1. 팀 공통 데이터
`docs/team-baseline.md`대로 `python scripts/setup_team.py`를 먼저 실행한다.

### 1-2. 라이브러리
팀 공통 세팅(표준 라이브러리)에 더해 아래가 필요하다.

```bash
pip install torch torchvision albumentations opencv-python pillow numpy
```

- Windows + NVIDIA GPU: PyTorch 홈페이지에서 CUDA 버전 설치 명령을 받아 torch를 설치한다.
- Mac(M1/M2): 기본 설치로 Apple GPU(MPS)를 자동으로 쓴다. RTX 3070 Ti 기준 D 학습이 91분이었고, Mac에서는 이보다 오래 걸린다.

### 1-3. AI Hub 데이터 (각자 신청)
AI Hub의 [경구약제 이미지 데이터](https://www.aihub.or.kr/aihubdata/data/view.do?dataSetSn=576)를 신청해서 받는다.
**이용 약관상 재배포가 금지라서 팀원끼리 파일을 주고받으면 안 된다.**

> ⚠️ **사용 금지 (대회 규칙):** `TL_2_조합.zip`, `TS_2_조합.zip`
> 스크립트가 폴더에서 이 파일을 발견하면 실행을 멈춘다.

받을 파일 (약 17GB):

| 종류 | 파일 |
|---|---|
| 라벨 (Training/Validation > 라벨링데이터 > 경구약제조합 5000종) | `TL_1_조합`, `TL_3_조합`, `TL_4_조합`, `TL_6_조합`, `VL_1_조합` |
| 이미지 (Training/Validation > 원천데이터 > 경구약제조합 5000종) | `TS_1_조합`, `TS_3_조합`, `TS_4_조합`, `TS_6_조합`, `VS_1_조합` |

- 이미지 파일은 `TS_1_조합.zip.part0`, `.part1073741824`처럼 조각으로 나뉘어 받아진다. **압축을 풀거나 합치지 않고 그대로 둔다.** 스크립트가 조각을 바로 읽는다.
- 저장소 밖에 두는 것을 권장한다 (실수로 커밋되지 않게). 예:

```
프로젝트_01/
├── health-eat-pill-detection/   ← 저장소
├── labels/                      ← 라벨 zip 5개 (하위 폴더에 있어도 됨)
└── images/                      ← 이미지 zip 조각들 (하위 폴더에 있어도 됨)
```

## 2. 실행 (저장소 루트에서)

```bash
# 1) 깨끗한 사진(알약이 전부 우리 56종) 추출 → data/external/aihub_clean/   (약 5분)
python scripts/aihub_extract_clean.py --labels-dir ../labels --images-dir ../images

# 2) B 학습: 라벨 위치 검사에 쓸 모델 → data/outputs/frcnn/B_team_aihub/   (약 20분)
python scripts/frcnn_train.py --name B_team_aihub --extra data/external/aihub_clean/annotations.json

# 3) 섞인 사진 추출: 56종이 아닌 알약을 배경으로 지운다 → data/external/aihub_mixed/   (약 10분)
#    먼저 --sample 8 로 견본만 만들어 preview/ 폴더에서 확인해 보는 것을 권장
python scripts/aihub_extract_mixed.py --labels-dir ../labels --images-dir ../images

# 4) 라벨 위치 검사: 박스가 실제 알약에서 어긋난 사진을 뺀다 → *_qa.json   (약 5분)
python scripts/aihub_qa_filter.py --model B_team_aihub --coco data/external/aihub_clean/annotations.json
python scripts/aihub_qa_filter.py --model B_team_aihub --coco data/external/aihub_mixed/annotations.json

# 5) D 학습 → data/outputs/frcnn/D_team_aihub_mixed/   (약 90분, RTX 3070 Ti)
python scripts/frcnn_train.py --name D_team_aihub_mixed \
    --extra data/external/aihub_clean/annotations_qa.json \
    --extra data/external/aihub_mixed/annotations_qa.json

# 6) 제출 파일: 사진당 개수 제한 없이 → submission_score0.001_maxall_nmsnone.csv
python scripts/frcnn_analyze.py --name D_team_aihub_mixed --make "score=0.001,max=none"
```

**D2 (섞인 사진을 더 많이):** 3)~6)을 `--target 250`, 다른 폴더 이름으로 반복한다 (학습 약 4시간).

```bash
python scripts/aihub_extract_mixed.py --labels-dir ../labels --images-dir ../images --target 250 --out data/external/aihub_mixed250
python scripts/aihub_qa_filter.py --model B_team_aihub --coco data/external/aihub_mixed250/annotations.json
python scripts/frcnn_train.py --name D2_team_aihub_mixed250 \
    --extra data/external/aihub_clean/annotations_qa.json \
    --extra data/external/aihub_mixed250/annotations_qa.json
python scripts/frcnn_analyze.py --name D2_team_aihub_mixed250 --make "score=0.001,max=none"
```

**E (앙상블):** 두 실험 모두 6)의 `frcnn_analyze.py`를 먼저 실행해야 한다 (`analysis/raw_*.json`이 필요).

```bash
python scripts/frcnn_ensemble.py --runs D_team_aihub_mixed D2_team_aihub_mixed250 --weights 1 2 --name E_D_D2
# → data/outputs/frcnn/E_D_D2/submission_wbf.csv
```

팀 데이터만으로 학습하려면 `--extra` 없이 `python scripts/frcnn_train.py --name A_team_only`.

**H1 / H2 (추가 클래스, #31):** #29와 같은 조건으로 AI Hub 사진을 모두 쓰고, 56종이 아닌 알약은 약 코드를 클래스로 학습한다. 제출 파일에는 추가 클래스 예측도 들어간다.

```bash
# 1) 데이터 만들기 → data/external/aihub_all/annotations.json (전부, H2), annotations_nosim.json (비슷한 사진 제외, H1)
python scripts/aihub_extract_all.py --labels-dir <라벨 zip 폴더> --images-dir <이미지 zip 폴더>

# 2) 학습 (약 2.5시간 / 4시간, RTX 3070 Ti)
python scripts/frcnn_train.py --name H1_team_aihub_all_nosim --extra data/external/aihub_all/annotations_nosim.json
python scripts/frcnn_train.py --name H2_team_aihub_all --extra data/external/aihub_all/annotations.json

# 3) 제출 파일 → submission_score0.001_maxall_nmsnone.csv (추가 클래스 포함, 이 파일을 제출)
python scripts/frcnn_analyze.py --name H2_team_aihub_all --make "score=0.001,max=none"
```

- `submission.csv`는 56종 예측만 들어 있다. `_only56.csv`는 비교용이다.
- 결과 폴더 이름은 `--name` 그대로다 (`_seed42`가 붙지 않는다).

**YH (다른 모델과 합치기):** 다른 모델의 제출 CSV만 있으면 된다. 검증 예측이 없어 로컬 채점은 하지 않는다.

```bash
# YOLO 제출 CSV = #34의 submission_yolo11s_epoch24_epoch33_640_B_box_average.csv
python scripts/ensemble_csv_frcnn.py --csv <YOLO 제출 CSV> --run H2_team_aihub_all --weights 2 1 --name YH_yolo_h2_wbf
# → data/outputs/frcnn/YH_yolo_h2_wbf/submission_wbf_2_1.csv

# YHH: H1을 더해 세 모델 합치기
python scripts/ensemble_csv_frcnn.py --csv <YOLO 제출 CSV> --run H2_team_aihub_all H1_team_aihub_all_nosim --weights 2 0.5 0.5 --name YHH_yolo_h2_h1_wbf
# → data/outputs/frcnn/YHH_yolo_h2_h1_wbf/submission_wbf_2_0.5_0.5.csv
```

- 두 모델은 클래스가 거의 같고(3,230개 중 3,225개) 박스 좌표만 조금 달랐다. 점수 상승은 박스 위치 보정 효과로 보인다.

## 3. 스크립트별 역할

| 스크립트 | 하는 일 | 주요 결과 |
|---|---|---|
| `aihub_extract_clean.py` | 알약이 전부 56종인 사진을 골라 팀 COCO 형식으로 변환. 라벨 오류·대회 사진과 중복 검사 | `annotations.json`, `report.json` |
| `aihub_extract_mixed.py` | 56종과 다른 알약이 섞인 사진에서 다른 알약을 지우고, 부족한 클래스부터 `--target`개(기본 100)까지 채움. 같은 조건이면 우리 알약이 많이 남는 사진 우선 | `annotations.json`, `preview/` (지우기 전후) |
| `aihub_qa_filter.py` | 학습된 모델 예측과 라벨 박스를 비교해 위치가 어긋난 사진 제외 | `*_qa.json`, `*_qa_report.json` |
| `frcnn_train.py` | 학습 → 팀 `evaluate.py`로 검증 채점 → 가장 좋은 epoch로 제출 파일 생성 | `best.pt`, `history.csv`, `submission.csv`, `result.json` |
| `frcnn_analyze.py` | 재학습 없이 후처리 비교, 오답 분석, 후처리를 바꾼 제출 파일 생성 | `analysis/report.md`, `analysis/raw_*.json`, `submission_*.csv` |
| `frcnn_ensemble.py` | 여러 실험의 예측을 WBF로 합침: 같은 클래스·IoU 0.55 이상인 박스를 score 가중 평균 | `submission_wbf.csv`, `result.json` |
| `ensemble_csv_frcnn.py` | 다른 모델의 제출 CSV와 Faster R-CNN 실험의 test 예측을 WBF로 합침 | `submission_wbf_*.csv`, `result.json` |
| `aihub_extract_all.py` | #29 조건으로 AI Hub 사진을 고르지 않고 모두 추출. 라벨 오류·팀 검증과 같은 알약 조합·대회 사진과 같은 파일 제외, 56종이 아닌 알약은 추가 클래스 | `annotations.json`, `annotations_nosim.json`, `report.json` |
| `aihub_similar_filter.py` | 만든 COCO에서 test·팀 검증과 비슷한 사진(DCT 지문 거리 ≤ 10)을 뺌 | `*_nosim.json` |

모든 결과는 `data/` 아래에 생긴다. `data/`는 커밋하지 않는다.

## 4. 알아둘 점

- **class 번호:** AI Hub 원본의 `category_id`는 대회와 다르다. 파일 이름의 약 코드(`K-001900` → `1900`)로 대회 `category_id`에 맞췄다.
- **사진당 4개 제한:** 대회 규칙이 아니다. 비슷한 알약을 같은 자리에 중복 예측하면 4개 안에 실제 알약이 못 들어가는 경우가 있어서, 제출할 때는 제한을 푸는 쪽이 낫다 (B → B①).
- **test와 비슷한 사진:** AI Hub는 일부 알약을 같은 자리에 둔 채 나머지만 바꿔 촬영했다. 그래서 섞인 사진 중 일부(D 기준 104장)는 test 사진과 같은 알약이 같은 위치·조명으로 찍혀 있다. 같은 사진은 아니고 금지 파일도 아니지만, Kaggle 점수가 실제 실력보다 높게 나올 수 있다.
- **보충할 수 없는 알약:** 3351, 3483은 허용된 AI Hub 조합 파일에 없다.
- **한계:** 실험마다 seed 42로 한 번씩만 실행했다. epoch당 사진 수가 달라서 데이터를 늘린 실험은 학습량도 함께 늘었다.
