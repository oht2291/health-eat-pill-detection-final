# 팀 공통 데이터 세팅

## 준비

Python 3.9 이상과 Kaggle에서 받은 원본 데이터가 필요합니다. 이 세팅은 Python 표준 라이브러리로 실행합니다.

저장소에 아래 구조로 압축을 풀어 둡니다.

~~~text
data/raw/
  train_images/
  train_annotations/
  test_images/
~~~

## 실행

공개 제출본에는 원본 데이터와 보정·분할 JSON이 없습니다. [config 입력 안내](../config/README.md)에 따라 기존 공통 설정을 승인된 경로에서 확보한 뒤 저장소 루트에서 아래 명령을 실행합니다.

~~~shell
python scripts/setup_team.py
~~~

이미지 밖 박스 1건과 중복 박스 3건의 좌표·면적을 보정하고, 박스 누락 8장은 학습과 검증에서 보류합니다. 학습 180장과 검증 44장에 같은 알약 조합이 섞이지 않는지 확인합니다. 범위 밖 박스를 고친 1장은 검증에, 중복 박스를 고친 3장은 학습에 포함됩니다.

결과는 `data/processed/team_baseline/`에 생성됩니다. 재실행하면 같은 결과를 확인합니다. 기존 내용이 다른 경우에는 중단하고 저장 경로를 알려줍니다.

| 생성 파일 | 용도 |
|---|---|
| `train_val_split.json` | 학습 180장, 검증 44장, 보류 8장의 파일명 |
| `train_annotations.json` | 학습 180장에 대한 보정된 COCO 라벨 |
| `validation_annotations.json` | 검증 44장의 고정 정답 라벨 |
| `validation_predictions_template.csv` | 모델별 검증 예측 CSV 양식 |

학습과 검증에는 각각의 JSON에 나열된 파일만 사용합니다. 이미지 파일은 `data/raw/train_images/`에서 읽습니다. YOLO에서 학습할 경우 위 라벨을 YOLO 형식으로 변환해 사용합니다.

## 공통 평가

모델이 검증 44장에 만든 예측을 CSV로 저장한 뒤, 아래 명령을 실행합니다.

~~~shell
python scripts/evaluate.py validation_predictions.csv
~~~

`image_id`는 검증 COCO JSON의 이미지 ID, `category_id`는 원래 알약 클래스 ID를 사용합니다. 박스는 원본 픽셀 기준의 좌상단 `x, y, width, height`로 기록하고, 검출이 없는 사진은 행을 생략할 수 있습니다.

평가는 IoU 0.75부터 0.95까지 0.05 간격으로 계산한 AP를 사용합니다. 검증 정답에 등장하는 클래스 30개를 평균합니다. 결과를 공유할 때는 신뢰도 기준과 중복 박스 제거 조건도 함께 적습니다.

## 팀 적용

팀 리뷰에서 `config/`의 보정 좌표 4건과 고정 검증 목록을 확인합니다. 병합된 `main`을 팀원이 가져온 뒤, 이 세팅을 각자 실행하고 실험용 브랜치를 만듭니다. 실험 결과 비교에는 팀에서 고정한 검증 사진과 정답을 사용합니다.
