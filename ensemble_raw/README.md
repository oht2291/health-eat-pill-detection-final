# ensemble_raw: Kaggle 0.99948 (YH) · 0.99957 (YHH) 앙상블 재료

YH = YOLO11s(Hoya-00님, Kaggle 0.99919) + Faster R-CNN H2(Kaggle 0.99780), WBF 2:1 → **Kaggle 0.99948** (팀 제출 34번)

YHH = YH 재료 + Faster R-CNN H1(Kaggle 0.99733), WBF 2:0.5:0.5 → **Kaggle 0.99957** (팀 제출 41번, 최종 제출 후보 #44)

## 파일

공개 제출본에는 재현 스크립트만 포함합니다. 아래 원본 예측 CSV와 학습 파일 목록은 별도 승인된 자료이므로, 저장 예측 재현 전에 필요한 입력을 같은 폴더에 준비해야 합니다. 자세한 범위는 [공개 제출 자료 안내](../docs/PUBLIC_SUBMISSION.md)를 참고하세요.
| 파일 | 내용 | 행 |
|---|---|---|
| h2_test_raw.csv | H2 test 예측 **원본** (score ≥ 0.001, 사진당 제한 없음, WBF·후처리 전) | 6,651 |
| h1_test_raw.csv | H1 test 예측 **원본** (H2와 같은 조건) | 6,971 |
| yolo_test_used.csv | YH에 넣은 YOLO 예측 = Hoya-00님 0.99919 **제출 CSV 그대로** (열 형식만 바꿈) | 3,230 |
| h2_train_images.csv | H2 학습 사진 파일 이름 (팀 train 180 + AI Hub 7,301) | 7,481 |
| reproduce_yh.py | YOLO·H2 CSV 2개로 0.99948 파일을 다시 만드는 코드 (표준 라이브러리만) | |
| reproduce_yhh.py | YOLO·H2·H1 CSV 3개로 0.99957 파일을 다시 만드는 코드 (`reproduce_yh.py`의 `wbf()` 사용) | |

열: `image_id`(Kaggle 제출과 같은 숫자), `file_name`, `category_id`(K-코드 숫자), `score`, `x1, y1, x2, y2`(원본 픽셀 좌표). 사진마다 score 높은 순.

⚠️ **yolo_test_used.csv는 원본(raw)이 아니에요.** Hoya-00님 제출 CSV에서 받은 것이라 이미 후처리된 상태예요(사진당 3~4개, score 0.286 이상, epoch24·33 박스 평균). 0.99948을 다시 만드는 데는 이 파일이 정확한 입력이에요. YOLO의 진짜 원본 예측, 가중치, 학습 사진 목록은 Hoya-00님 자료예요.

## 다시 만들기 (확인 완료: 제출 파일과 바이트 단위로 같음)
```
python ensemble_raw/reproduce_yh.py --out submission_yh.csv     # 34번 YH, 4,305행
python ensemble_raw/reproduce_yhh.py --out submission_yhh.csv   # 41번 YHH, 4,231행
```

| 팀 제출 | 제출 파일 | SHA-256 |
|---|---|---|
| 34 (YH) | `submission_wbf_yolo2_h21.csv` | `97afe0822067b5dc97d6f5c37a6b841dc179f0988a5060d609128f0148dcce73` |
| 41 (YHH) | `submission_wbf_2_0.5_0.5.csv` | `c5f422b46c2439a77a5fee17d95176b8cdf40c1fef62f0ea2c06ba51fa0d5e7b` |

## 0.99948 WBF 설정
`ensemble_boxes` 라이브러리가 아니라 직접 구현이에요 (`scripts/frcnn_ensemble.py`의 `wbf()`, 실행은 `scripts/ensemble_csv_frcnn.py`).

| 항목 | 값 |
|---|---|
| 모델별 비율 | YOLO 2 : H2 1 (YHH는 YOLO 2 : H2 0.5 : H1 0.5) |
| iou_thr | 0.55 (같은 클래스끼리만 묶음) |
| skip_box_thr | 0.001 (가중치 곱하기 **전** score 기준) |
| 묶는 방법 | 가중 score 높은 순으로 줄 세우고, 같은 클래스 묶음 중 **현재 합쳐진 박스**와 IoU가 가장 큰 곳(≥ 0.55)에 넣음 |
| 좌표 | 묶음 안 박스를 (score × 가중치)로 가중 평균 |
| conf_type | 묶음 안 (score × 가중치) 합 ÷ 가중치 총합(YH·YHH 모두 3), 최대 1. 한 모델만 찾은 박스는 점수가 그만큼 낮아짐 |
| WBF 뒤 처리 | score ≥ 0.001 (사실상 그대로), 사진당 개수 제한 없음, NMS 없음 |
| 좌표 반올림 | x, y, w, h 각각 정수로 반올림, score 소수 4자리, w·h가 0이면 버림 |

※ ensemble_boxes의 `conf_type='avg'`와는 점수 계산이 조금 달라요(라이브러리는 묶음에 들어온 모델 수로 다시 보정함). 같은 결과가 필요하면 reproduce_yh.py의 `wbf()`를 써 주세요.

## 로컬 검증용
- **H2 가중치**: 드라이브 링크로 따로 공유 (best.pt + classes.json, 저장소에는 안 올림)
- **추론 코드**: `scripts/frcnn_predict.py` (전처리, 클래스 번호 → K-코드 변환 포함)
  ```
  python scripts/frcnn_predict.py --weights-dir 받은H2폴더 --images 사진폴더 --out pred.csv
  ```
  test 3장으로 h2_test_raw.csv와 같은 결과가 나오는 것 확인
- **H2 검증 사진**: 팀 공통 검증 44장 (`data/processed/team_baseline`의 val, 학습에는 안 씀)
- **H2 학습 사진**: h2_train_images.csv. AI Hub는 TS_1·TS_3·TS_4·TS_6·VS_1 묶음에서 라벨 검사를 통과한 사진 **거의 전부**라, 추가 검증 사진은 다른 묶음에서 고르는 게 좋아요. TS_2/TL_2 조합은 사용 금지예요.
