# Health Eat — 경구약제 객체 검출

이 저장소는 공개 제출용으로 선별한 코드·보고서·집계 실험 결과입니다. [자료 범위와 재현 조건](docs/PUBLIC_SUBMISSION.md)에서 별도 준비할 입력과 공개 확인이 필요한 항목을 확인할 수 있습니다.

### 저장소 운영 방침

운영진 안내에 따라 [기존 팀 협업 저장소](https://github.com/oht2291/health-eat-pill-detection)는 Private으로 유지하며 작업 기록, 기존 Git 이력과 실험 자료를 보존합니다. 별도 제출용 저장소 `oht2291/health-eat-pill-detection-final`은 새로운 Git 이력으로 관리하며 검토된 코드, 최종 보고서, 테스트 및 집계 결과를 포함합니다. 공개 제출 범위는 이 선별본으로 한정하며, 원본 자료와 협업 기록은 기존 Private 저장소 또는 팀이 승인한 외부 자료 경로에서 관리합니다.

### 평가자 접근 안내

최종 보고서는 기존 협업 저장소의 PR 및 Issue를 참조합니다. 평가자는 팀의 초대를 수락한 뒤 [기존 협업 저장소](https://github.com/oht2291/health-eat-pill-detection)에서 해당 기록을 열람할 수 있습니다. 추가 접근이 필요한 경우 팀장 또는 운영진에게 열람 권한을 요청해 주세요.

43번 대표 모델의 실제 재현에 필요한 `final_43.zip`은 접근 권한 승인 후 [기존 협업 저장소 README 4절](https://github.com/oht2291/health-eat-pill-detection/blob/main/README.md)에서 다운로드 안내를 확인할 수 있습니다. 재호님이 공유한 패키지는 링크 보유자가 다운로드할 수 있도록 설정됐으며 링크 사용 동의도 확인했습니다. 모델 가중치·원본 예측·기준 제출 CSV가 포함되어 있어 자료의 외부 공개 재배포 범위는 별도 확인이 필요합니다. 평가용 다운로드는 기존 Private 저장소의 안내를 따릅니다. 원본 데이터와 추가 재현 자료의 제공은 팀이 승인한 경로로 요청해 주세요.

Health Eat은 한 장의 이미지에서 여러 경구약제의 위치와 품목 코드(K-코드)를 예측하는 객체 검출 프로젝트입니다. 대회 데이터의 라벨을 정제하고 AI Hub 경구약제 데이터로 학습 대상을 확장했으며, 여러 검출 모델의 예측을 결합해 위치와 품목 예측을 개선하는 실험을 진행했습니다. 최종 발표의 대표 모델은 팀 제출 **43번 앙상블**입니다.

## 1. 데이터와 클래스 확장

- 초기 대회 학습 데이터의 56종으로 YOLO와 Faster R-CNN을 학습했습니다. 이미지 밖 좌표 1건과 중복 박스 3건을 보정하고 라벨 누락 8장을 보류했습니다. 팀 공통 분할은 학습 180장, 검증 44장으로 구성했습니다.
- 56종 모델의 로컬 검증과 Kaggle Public 점수 차이를 조사하면서 대회 테스트에 학습 대상 밖의 품목이 존재할 가능성을 분석했습니다. 허용된 AI Hub 데이터의 추가 62종을 학습 대상으로 편입하여 118종으로 확장했습니다.
- 외부 데이터의 품목 코드, 라벨 위치, 원본 이미지 및 유사 장면 여부를 검토했습니다. 모델별 학습 데이터와 검증셋이 다를 수 있으므로 상세 실험 기록의 조건을 함께 확인합니다.

관련 기록: [팀 공통 데이터 세팅](docs/team-baseline.md), [56종 오류 분석](experiments/yolo56_error_analysis/README.md), [미등록 클래스 탐색](june/05_test_unknown_pills.ipynb), [118종 학습](june/06_aihub_118_training.ipynb), [외부 원본 선별](docs/aihub-original-screening.md).

## 2. 주요 모델 및 제출 결과

아래 점수는 저장소의 실험 기록에 남은 Kaggle Public 점수입니다. 최종 Private 점수 및 순위는 확인이 필요합니다.

| 모델 / 제출 | 구성과 역할 | Public |
| --- | --- | ---: |
| YOLO11s E33 | 118종 단일 모델 기준선 | 0.99919 |
| YOLO11m E28 | 모델 규모 확장과 추론 효율 비교 | 0.99739 |
| Faster R-CNN H1 / H2 | 115종 검출 모델, 학습 데이터 구성 비교 | 0.99733 / 0.99780 |
| 34번 YH | YOLO11s E24·E33 좌표 평균 + H2, WBF 2:1 | 0.99948 |
| **41번 YHH** | YOLO11s + H2 + H1, WBF 2:0.5:0.5 | **0.99957** |
| **43번 대표 앙상블** | 34번 YH에 RT-DETR-L E31을 이용한 좌표 보정 추가 | **0.99957** |

41번은 YOLO11s와 Faster R-CNN H2·H1 등 세 모델의 예측 결과를 결합합니다. H1과 H2는 동일한 Faster R-CNN 구조에 서로 다른 학습 데이터 구성을 적용한 모델입니다. 43번(노트북 63번)은 YOLO11s E24·E33과 H2를 결합한 뒤 동일 클래스이고 IoU ≥ 0.75인 RT-DETR-L 후보와 일대일 대응시켜 각 경계를 RT 후보 방향으로 10% 이동합니다. 마지막에 좌표를 소수 둘째 자리, 점수를 소수 넷째 자리로 반올림합니다. 두 제출의 Public 표시값은 같고 구성 및 제출 CSV는 서로 다릅니다.

- [41번 및 34번의 저장 예측 기반 재현](ensemble_raw/README.md)
- [43번의 RT-DETR-L 좌표 보정 실험](experiments/rtdetr_fusion/README.md)
- [YOLO11m 비교](experiments/yolo11m_118/README.md)
- [Faster R-CNN 외부 데이터 실험](docs/frcnn-aihub.md)
- [최종 대표 모델 재현 절차와 공개 범위](reproduction/final43/README.md)

## 3. 저장소 구성

| 경로 | 용도 |
| --- | --- |
| [`config/`](config/) | 공통 라벨 보정값과 고정 데이터 분할 설정 |
| [`docs/`](docs/) | 환경 설치, 데이터 준비, 외부 데이터 실험 문서 |
| [`scripts/`](scripts/) | 데이터 처리, 평가, Faster R-CNN 학습·예측 및 결합 |
| [`june/`](june/) | 초기 데이터 진단, 118종 학습 및 강건성 실험 노트북과 코드 |
| [`notebooks/`](notebooks/) | YOLO11s 118종 학습·제출 실험 |
| [`ensemble_raw/`](ensemble_raw/) | 34번·41번 저장 예측 및 재현 코드 |
| [`experiments/yolo56_error_analysis/`](experiments/yolo56_error_analysis/) | 56종 검출 오류, 추가 학습, 비교표 |
| [`experiments/yolo11s_structure/`](experiments/yolo11s_structure/) | YOLO11s 구조 경량화·가림·순전파 비교 |
| [`experiments/yolo11m_118/`](experiments/yolo11m_118/) | YOLO11m 학습, 좌표 앙상블, 모델 효율 비교 |
| [`experiments/rtdetr_fusion/`](experiments/rtdetr_fusion/) | RT-DETR-L 좌표 보정, 검증표 및 결합 로직 |
| [`experiments/realworld_validation/`](experiments/realworld_validation/) | E33 및 43번 실환경 검증 노트북, CSV·JSON·집계 PNG |
| [`demo/health_eat/`](demo/health_eat/) | 43번 Gradio 시연 앱, 의존성, 자동 테스트 및 장치별 검증 기록 |
| [`reproduction/final43/`](reproduction/final43/) | 43번 재현 코드·의존성·해시 목록 (별도 입력 필요) |

팀 공통 환경 설치는 [환경 설정 안내](docs/environment.md)와 [requirements.txt](requirements.txt)를 참고하세요. Python 3.11 및 운영체제와 장치에 맞는 PyTorch·Torchvision을 준비합니다. 팀 공통 데이터가 필요한 실험은 [데이터 세팅 안내](docs/team-baseline.md)에 따라 저장소 루트의 `data/raw/`에 정당하게 받은 자료를 배치하고 [공통 보정·분할 설정](config/README.md)을 별도 준비합니다.

`data/`, 가중치, 로컬 재현 패키지, 개인 촬영 사진 및 생성된 실행 출력은 팀이 허용한 방법으로 별도 관리합니다. 추적 중인 비교표·검증 설정·집계 시각화와 재현 코드는 저장소의 실험 근거로 보관합니다. 새 실험 결과를 공유할 때는 원본 이미지, 데이터·가중치, 내부 경로 및 민감정보가 포함되지 않았는지 검토합니다. 공개본에서는 노트북 실행 출력과 개인별 사진·예측 기록, 대회 제출 CSV, 원본 파일명 목록을 제외했습니다. 기존 수치는 보고서 및 집계 근거에서 확인할 수 있습니다.

## 4. 43번 대표 앙상블 재현

43번의 [재현 코드](reproduction/final43/)를 포함합니다. 실제 재현·추론에는 팀의 별도 `final_43.zip` 패키지 또는 동일한 승인된 입력이 필요합니다. 이 패키지에는 모델 가중치, 원본 예측 결과, 기준 제출 CSV 및 클래스 매핑이 포함되어 있으며 승인된 평가자 접근 경로에서 제공됩니다. 평가자는 위 접근 안내에 따라 기존 Private 협업 저장소의 README 4절에서 팀 공유 패키지의 접근 방법을 확인할 수 있습니다. 원본 배포본을 받으면 별도 폴더에 압축을 풀고 저장소의 `scripts/`에 덮어쓰지 않습니다. 예시 폴더 구조는 다음과 같습니다.

```text
프로젝트 상위 폴더/
  health-eat-pill-detection-final/
    data/raw/test_images/       # 가중치 재추론 시 별도 준비 (842장)
  final_43/
    README.md
    requirements.txt
    SHA256SUMS.txt
    scripts/
    models/                    # 가중치 4개 및 클래스 매핑
    ensemble_raw/              # 43번 결합 입력 예측
    reference/                 # 43번 기준 제출 CSV
    notebooks/presentation/
  realworld_data/
    original/                  # 실환경 실험용 원본 47장 + 참조 1장
    cropped_preview/           # 기존 크롭 17장
```

가중치 파일은 `yolo11s_e24.pt`, `yolo11s_e33.pt`, `faster_rcnn_h2.pt`, `rtdetr_l_e31.pt`이며 `class_map.csv` 및 `h2_classes.json`을 함께 준비합니다. 저장 예측으로 43번 CSV를 대조하는 작업에는 Python 3.11 표준 라이브러리만 필요합니다.

승인된 원본 배포본을 압축을 푼 **final_43 폴더**에서 아래 명령을 실행합니다. 입력 없이 공개 코드만 받은 경우 [코드 전용 실행 안내](reproduction/final43/README.md)의 합성 테스트 4건을 실행할 수 있습니다.

```bash
python -m scripts.verify --all
python -m scripts.test_43
python -m scripts.reproduce_43
```

`verify --all`은 원본 배포 파일 전체를 검사하고, `reproduce_43`은 저장 예측을 메모리에서 결합해 기준 CSV와 바이트 단위로 대조합니다. 별도 CSV가 필요하면 `python -m scripts.reproduce_43 --out runs/reproduced_43.csv`로 저장할 수 있습니다. 노트북을 실행·저장한 작업본은 원본 ZIP과 해시가 달라질 수 있으므로 핵심 입력과 기준 자료를 검사하는 `python -m scripts.verify`도 사용합니다. 원본 배포본의 해시 목록은 유지합니다.

| 기존 검증 항목 | 결과 |
| --- | --- |
| 원본 ZIP SHA-256 검증 | 24/24 일치 |
| 패키지 단위 테스트 | 5/5 통과 |
| 저장 예측 기반 CSV 재현 | 842장, 데이터 4,305행, 원본과 완전 일치 |
| 기준 CSV SHA-256 | `81f77ffe1bc67a4a316bf267fe64d4dbad1ed07058183053dffb2af252e4c16c` |
| RTX 5070 가중치 기반 재추론 (confidence ≥ 0.25) | 3,233개 중 3,233개 대응, 누락·추가 0개, 최대 경계 차이 1.32px, 팀 신규 허용 기준 PASS |

가중치 기반 재추론은 기기와 배치에 따라 예측이 달라질 수 있습니다. 전체 842장 재추론 결과는 기준 CSV와 완전히 일치하지 않았으며, 위 통과 기록은 confidence 0.25 이상인 후보에 대한 비교입니다. 기존 결과와 허용 기준 검증 기록은 [자료 범위 및 재현 조건](docs/PUBLIC_SUBMISSION.md)과 [최종 보고서](docs/HealthEat_Final_Report.pdf)를 함께 확인합니다.

실제 추론 환경은 Python 3.11, 장치에 맞는 PyTorch·Torchvision 및 패키지의 `requirements.txt`가 필요합니다. 사진 추론 예시는 아래와 같습니다. `../realworld_data/original` 전체를 지정하면 참조용 48번도 포함되므로 개별 실험의 매니페스트 조건을 확인한 뒤 사용하세요.

```bash
# final_43 폴더에서 팀원이 별도로 준비한 샘플 사진 폴더 지정
python -m scripts.inference --images "사진폴더" --device auto --batch 1 --threshold 0.25 --visualize
```

사진 모드는 FP32, AMP 비활성화, `competition=False`로 대회용 강제 후보 유지 기능을 끕니다. CUDA → MPS → CPU 자동 선택을 지원합니다. Gradio 사진 모드는 Windows CUDA·CPU 및 Mac MPS 실기기에서 검증했습니다. 전체 대회 재추론은 긴 GPU 작업이므로 필요할 때 패키지 README의 절차를 따릅니다. Mac에서 842장 전체를 재추론한 결과는 확인되지 않았습니다.

### 04·05 노트북 재현 시 알려진 경로 문제

패키지의 `notebooks/presentation/04_final43_verification.ipynb` 및 `05_real_image_test.ipynb`는 현재 폴더와 상위 폴더를 탐색합니다. 저장소와 `final_43`을 나란히 둔 구조에서는 인접 저장소의 데이터 폴더를 탐색하지 못해 `TEST`와 `PHOTOS`가 존재하지 않는 기본 경로를 가리킬 수 있습니다. 실행 전 각각 실제 842장 입력 경로와 별도로 준비한 사진 폴더를 지정해야 합니다.

후속 작업에서는 패키지 위치와 저장소·사진 위치를 개별 설정할 수 있도록 탐색 로직을 개선하고, 로컬 04번 작업본에 추가된 신규 허용 기준 검증 셀의 절대경로와 고정 실행 ID도 입력으로 바꾸어 새 결과 경로에 저장하도록 보완합니다. 기본 샘플 모드를 유지하고 기존 결과는 보존합니다.

## 5. Gradio 발표용 시연

Gradio 시연은 Windows·Mac에서 검증한 협업 저장소의 최신 코드를 포함합니다. 저장소의 [시연 README](demo/health_eat/README.md)에서 설치·실행 방법을 확인할 수 있습니다.

공개 제출용 저장소 루트에서 실행합니다. 다음은 승인된 `final_43` 패키지가 저장소와 나란히 있는 경우의 예시입니다. 별도 입력을 공개 코드 전용 폴더에 준비했다면 `--package reproduction/final43`로 지정할 수 있습니다.

```bash
cd health-eat-pill-detection-final
conda activate pill
python -m pip check
# Gradio가 없는 경우 시연 README의 운영체제별 버전 고정 설치 절차를 따른다.
python -m demo.health_eat.app --package "../final_43" --device auto
```

브라우저에서 `http://127.0.0.1:7860`을 열어 사진을 업로드하고, 기본 confidence 0.25에서 검출을 시작합니다. 모델은 서버 시작 시 한 번 로드하며 결과 이미지, 품목 코드, 검증된 로컬 메타데이터가 있는 경우 약품명, confidence, 검출 수 및 시간 정보를 표시합니다. 서버는 127.0.0.1 및 `share=False` 조건으로 실행합니다. 첫 추론의 초기 설정 비용을 줄이려면 발표 전 샘플 사진으로 사전 검출합니다.

```bash
python -m unittest discover -s demo/health_eat -v
```

[검증 기록](demo/health_eat/VALIDATION.md)에는 자동 테스트 13/13 통과, CUDA·CPU 실기기 검증 및 118종 품목명 매핑이 기록되어 있습니다. 2026-12-21 이준님이 커밋 `fd4414b`를 Mac 실기기에서 실행하여 MPS 자동 선택과 사진 검출을 확인했습니다. Gradio 시연의 CUDA·CPU·MPS 실기기 검증이 완료되었습니다.

| Mac MPS 검증 항목 | 결과 |
| --- | --- |
| 장치 자동 선택 | `auto → mps / mps / FP32` |
| `coin_05.jpg` | `K-020014` (마도파정), confidence 0.9956. 기준 0.75에서도 검출 유지 |
| `coin_04.jpg` | confidence 기준 0.75에서 검출 사라짐 |

동전 사진에서도 높은 confidence의 약품 후보가 표시된 사례로, 실제 품목 식별에는 사용할 수 없습니다. [장치별 검증 기록](demo/health_eat/VALIDATION.md)을 참고하세요.

## 6. 평가 결과 해석과 실환경 검증

Kaggle Public 점수는 대회 평가 데이터에 대한 기록이며, 팀의 로컬 mAP75-95는 정답 라벨이 있는 지정 검증셋의 AP를 IoU 0.75~0.95에서 평균한 평가값입니다. 검증 이미지의 구성과 수가 다른 실험끼리는 직접적인 성능 순위를 단정하기 어렵습니다.

실환경 실험의 목적은 학습 대상 밖의 알약을 기존 품목으로 잘못 배정하거나 과도하게 검출하는 반응을 확인하는 것입니다. 저장된 원본 47장에 confidence 0.25를 적용한 결과는 다음과 같습니다.

| 관측 지표 | E33 단독 | 43번 앙상블 |
| --- | ---: | ---: |
| 검출 발생 이미지 | 34장 (72.34%) | 29장 (61.70%) |
| 미검출 이미지 | 13장 | 18장 |
| 검출 박스 | 57개 | 44개 |
| K-033878 예측 | 33개 (57.89%) | 30개 (68.18%) |

미등록 전용 집합이라는 전제가 성립하면 후보 감소는 오탐 억제 방향으로 해석할 수 있습니다. 그러나 이미지별 정답 약 코드가 없어 등록 품목 포함 여부를 확인하지 못했습니다. 위 검출 발생 비율은 Accuracy·Recall·mAP로 사용할 수 없으며, 등록 알약의 검출 성능 향상 역시 확정할 수 없습니다. 두 모델은 confidence 산출 방식이 다르고 K-033878 집중 현상은 지속됐습니다. 원본·크롭 17쌍에서 크롭의 일관된 개선 효과도 확인되지 않았습니다.

- [실환경 검증 상세 분석](experiments/realworld_validation/README.md)
- [E33 단독 결과](experiments/realworld_validation/results/yolo11s_e33/)
- [43번 비교 결과 및 시각화](experiments/realworld_validation/results/e33_vs_ensemble43/20261217_160922_522247/)
- [환경·경로 호환성 안내](experiments/realworld_validation/README.md)

Confidence는 실제 품목 일치 확률을 보장하지 않습니다. 이 프로젝트는 연구 및 발표 시연용이며 실제 약품 식별이나 복약 판단에 사용할 수 없습니다.

## 7. 최종 제출 자료

| 자료 | 상태 |
| --- | --- |
| 최종 코드와 실험 기록 | 위 저장소 경로 참고 |
| 대표 모델 재현 패키지 | [기존 협업 저장소의 재현 안내](https://github.com/oht2291/health-eat-pill-detection/blob/main/README.md) 4절 (평가자 접근 권한 필요) · [재현 코드 및 입력 안내](reproduction/final43/README.md) |
| 최종 보고서 PDF | [다운로드 (PDF)](docs/HealthEat_Final_Report.pdf) · 원본 보고서의 협업 저장소 내부 참조 링크는 접근 제한 가능 |
| 팀원 협업일지 | 아래 개인별 협업일지 및 [팀 통합 협업일지](https://app.notion.com/p/4302c92ceddc806882c5e82789515db8) 참고 |
| 발표 슬라이드·시연 영상·캡처 | 공개 자료 링크 미확정 |
| 최종 Kaggle Private 점수 및 순위 | 공식 결과 미확인 |
| Gradio 시연 | 검증된 코드 포함 · [실행 안내](demo/health_eat/README.md) |
| Mac MPS 실기기 | 시연 검증 완료 (`fd4414b`) · [검증 기록](demo/health_eat/VALIDATION.md) |

### 개인별 협업일지

| 팀원 | 협업일지 |
| --- | --- |
| 오해택 (팀장) | [개인 협업일지](https://app.notion.com/p/43d2c92ceddc8121b6b4d8507af295c6) |
| 이준 | [개인 협업일지](https://app.notion.com/p/43d2c92ceddc81219c12ce2090c8dc74) |
| 임재호 | [개인 협업일지](https://app.notion.com/p/43d2c92ceddc8195b347e5c458a76d4e) |
| 육소라 | [개인 협업일지](https://app.notion.com/p/43d2c92ceddc812a97b0d1aa0f7069e8) |

[팀 통합 협업일지](https://app.notion.com/p/4302c92ceddc806882c5e82789515db8)
