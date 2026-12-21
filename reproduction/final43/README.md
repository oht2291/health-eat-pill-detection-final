# 43번 앙상블 코드 전용 재현

이 폴더는 팀 대표 43번 모델의 원본 배포 패키지에서 Python 소스, `requirements.txt`, 원본 SHA-256 목록만 선별한 복사본입니다. 모델 가중치, 클래스 매핑, 대회 예측 CSV 및 기준 제출 CSV는 별도 입력입니다. 패키지 링크 사용 동의는 확인했으며 자료 전체의 외부 공개 재배포 허용 범위는 별도 확인 대상입니다. 평가자는 [제출용 README의 평가자 접근 안내](../../README.md#평가자-접근-안내)에 따라 기존 Private 협업 저장소 초대를 수락한 뒤 해당 README 4절의 패키지 안내를 확인할 수 있습니다.

## 입력 없이 검증하기

이 폴더에서 Python 3.11 표준 라이브러리로 다음 합성 예제 4건을 실행합니다.

```bash
python -m unittest scripts.test_43.Rules.test_empty_background scripts.test_43.Rules.test_use_aux_once scripts.test_43.Rules.test_shift_without_reclassification scripts.test_43.Rules.test_one_to_one -v
```

## 저장 예측으로 43번 완전 재현

팀 또는 운영진에게 승인된 원본 패키지의 다음 입력을 요청합니다. 기존 파일 이름을 그대로 준비합니다.

```text
ensemble_raw/
  yolo_test_used.csv
  h2_test_raw.csv
  rt31_test_ge025.csv
reference/
  submission_63_yolo_h2_rt31_box10_decimal.csv
```

이 폴더에 준비하면 가중치 없이 실행할 수 있습니다.

```bash
python -m scripts.reproduce_43
python -m scripts.test_43
```

842장·4,305행 및 SHA-256 `81f77ffe1bc67a4a316bf267fe64d4dbad1ed07058183053dffb2af252e4c16c`의 완전 일치가 재현 기준입니다. 기존 입력·기준 파일은 읽기만 합니다. `--out runs/reproduced_43.csv`를 추가하면 별도 결과를 저장할 수 있습니다.

## 모델 추론과 Gradio

실제 추론에는 운영체제에 맞는 PyTorch/Torchvision과 [requirements.txt](requirements.txt), 승인된 다음 파일이 추가로 필요합니다.

```text
models/
  yolo11s_e24.pt
  yolo11s_e33.pt
  faster_rcnn_h2.pt
  rtdetr_l_e31.pt
  class_map.csv
  h2_classes.json
```

패키지의 원본 예측과 기준 CSV까지 갖추면 `python -m scripts.verify`로 모델·입력·기준 자료의 SHA-256을 확인합니다. `verify --all`은 노트북·문서·코드까지 온전한 배포 원본 ZIP을 압축 해제한 폴더에만 사용합니다. 이 코드 전용 폴더에서는 원본 배포 파일 전체가 존재하지 않습니다.

기존 앙상블 로직을 사용하며 사진 모드는 FP32, batch 1, `competition=False`입니다. 입력 사진이 있는 폴더를 지정합니다.

```bash
python -m scripts.inference --images "사진폴더" --device auto --batch 1 --threshold 0.25 --visualize
```

저장소 루트에서는 필요한 모델·매핑을 이 폴더에 준비한 후 다음과 같이 시연 앱을 실행할 수 있습니다.

```bash
python -m demo.health_eat.app --package reproduction/final43 --device auto
```

[시연 설치 및 실행 안내](../../demo/health_eat/README.md)와 [공개 범위 및 별도 자료](../../docs/PUBLIC_SUBMISSION.md)를 확인하세요. 실제 약품 식별이나 복약 판단에 사용하지 않습니다.
