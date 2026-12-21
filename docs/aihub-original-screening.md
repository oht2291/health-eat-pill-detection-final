# AI Hub 원본 조합 사진 선별

원본 사진에 기록된 약종을 모두 확인해 학습 후보를 선별합니다. 파일명에 포함된 약종 코드, JSON의 `drug_N`, 폴더명, 품목기준코드, 원본 박스 좌표를 대조합니다. 원본 사진은 마스킹 없이 읽습니다.

## 실행 방법

팀 공통 데이터 세팅에 사용한 프로젝트 루트에서 실행합니다. Python 환경에 NumPy와 OpenCV가 필요합니다. 원본 압축은 아래 이름으로 두고, 기존 TS_6 검증을 만든 환경에서는 해당 분할 파일도 사용합니다.

```text
data/
  raw/
    train_images/
    train_annotations/
    test_images/
  external/
    images/  TS_1_조합.tar, TS_3_조합.tar, TS_4_조합.tar, TS_6_조합.tar, VS_1_조합.tar
    labels/  TL_1_조합.tar, TL_3_조합.tar, TL_4_조합.tar, TL_6_조합.tar, VL_1_조합.tar
```

```powershell
python scripts/screen_aihub_original.py . data/processed/aihub_original_all_classes
```

아래 파일은 각자 받은 데이터에서 로컬로 생성합니다.

| 파일 | 내용 |
| --- | --- |
| `manifest.csv` | 선별 이미지, 압축 내부 경로, 약종, 원본 픽셀 좌표 `[x, y, width, height]` |
| `class_counts.csv` | 약종별 이미지·박스 수 |
| `audit.csv` | 선택·제외·보류 판단과 사유, 가장 가까운 검증·테스트 참조 및 지문 거리 |
| `review_examples.png` | 원본 이미지에 기존 약종을 초록색, 추가 약종을 노란색 박스로 표시한 예시 |
| `summary.json` | 묶음별 검사 및 선별 건수 |

## 기준 실행 결과

| 묶음 | 선별 이미지 |
| --- | ---: |
| TS_1 | 1,025 |
| TS_3 | 951 |
| TS_4 | 640 |
| TS_6 | 716 |
| VS_1 | 990 |
| 합계 | **4,322** |

총 **16,600박스, 112종**을 선별했습니다. 기존 약종 54종과 추가 약종 58종입니다. 대표 9장을 원본과 다시 대조하여 박스 표시를 확인했습니다.

보류 2,882장은 64비트 지문 거리 10 이하에 해당합니다. 가장 가까운 기준이 Kaggle 테스트인 경우 2,696장, 팀 공통 검증 73장, 기존 TS_6 외부 검증 113장이었습니다. 지문은 유사 장면을 넓게 찾는 용도라 동일 장면 여부에는 추가 검토가 필요합니다.

[클래스별 집계](aihub-original-screening-classes.csv)를 참고하세요. 기준 실행에는 기존 TS_6 외부 검증 23장도 포함했습니다. `data/processed/ts6_original_ab/split.json`이 없는 환경에서는 팀 공통 검증과 Kaggle 테스트로만 유사도를 확인하므로 집계가 달라질 수 있습니다. 새 약종의 제출 허용 여부는 별도 확인이 필요합니다.

[AI Hub 경구약제 이미지 데이터](https://www.aihub.or.kr/aihubdata/data/view.do?currMenu=115&dataSetSn=576&topMenu=100) · [AI Hub FAQ](https://aihub.or.kr/aihubnews/faq/list.do)
