# 공개 제출본의 자료 범위 및 재현 조건

현재 협업 저장소의 최신 작업본에서 필요한 코드와 확인된 집계 근거를 선별했습니다. 과거 Git 이력은 포함하지 않았습니다.

## 제외 자료

| 경로 | 이유 |
| --- | --- |
| `config/bbox_corrections.json` | 보정 좌표·학습/검증 원본 파일 식별자 포함 |
| `config/train_val_split.json` | 보정 좌표·학습/검증 원본 파일 식별자 포함 |
| `ensemble_raw/h1_test_raw.csv` | 대회 예측 또는 학습 파일명 목록, 재배포 미확인 |
| `ensemble_raw/h2_test_raw.csv` | 대회 예측 또는 학습 파일명 목록, 재배포 미확인 |
| `ensemble_raw/h2_train_images.csv` | 대회 예측 또는 학습 파일명 목록, 재배포 미확인 |
| `ensemble_raw/yolo_test_used.csv` | 대회 예측 또는 학습 파일명 목록, 재배포 미확인 |
| `experiments/realworld_validation/results/e33_vs_ensemble43/20261217_160922_522247/crop_pair_comparison.csv` | 사진별 식별자·검출 정보·좌표·해시, 공개 미확인 |
| `experiments/realworld_validation/results/e33_vs_ensemble43/20261217_160922_522247/detection_results.csv` | 사진별 식별자·검출 정보·좌표·해시, 공개 미확인 |
| `experiments/realworld_validation/results/e33_vs_ensemble43/20261217_160922_522247/image_comparison.csv` | 사진별 식별자·검출 정보·좌표·해시, 공개 미확인 |
| `experiments/realworld_validation/results/e33_vs_ensemble43/20261217_160922_522247/image_results.csv` | 사진별 식별자·검출 정보·좌표·해시, 공개 미확인 |
| `experiments/realworld_validation/results/e33_vs_ensemble43/20261217_160922_522247/input_manifest.csv` | 사진별 식별자·검출 정보·좌표·해시, 공개 미확인 |
| `experiments/realworld_validation/results/e33_vs_ensemble43/20261217_160922_522247/representative_examples.csv` | 사진별 식별자·검출 정보·좌표·해시, 공개 미확인 |
| `experiments/realworld_validation/results/yolo11s_e33/01_image_inventory.csv` | 사진별 원본/크롭 정보·예측·클래스 대응 기록, 공개 미확인 |
| `experiments/realworld_validation/results/yolo11s_e33/02_experiment_manifest.csv` | 사진별 원본/크롭 정보·예측·클래스 대응 기록, 공개 미확인 |
| `experiments/realworld_validation/results/yolo11s_e33/03_class_mapping.csv` | 사진별 원본/크롭 정보·예측·클래스 대응 기록, 공개 미확인 |
| `experiments/realworld_validation/results/yolo11s_e33/04_image_results.csv` | 사진별 원본/크롭 정보·예측·클래스 대응 기록, 공개 미확인 |
| `experiments/realworld_validation/results/yolo11s_e33/05_detection_results.csv` | 사진별 원본/크롭 정보·예측·클래스 대응 기록, 공개 미확인 |
| `experiments/realworld_validation/results/yolo11s_e33/09_crop_image_info.csv` | 사진별 원본/크롭 정보·예측·클래스 대응 기록, 공개 미확인 |
| `experiments/realworld_validation/results/yolo11s_e33/10_crop_image_results.csv` | 사진별 원본/크롭 정보·예측·클래스 대응 기록, 공개 미확인 |
| `experiments/realworld_validation/results/yolo11s_e33/11_crop_detection_results.csv` | 사진별 원본/크롭 정보·예측·클래스 대응 기록, 공개 미확인 |
| `experiments/realworld_validation/results/yolo11s_e33/12_crop_comparison.csv` | 사진별 원본/크롭 정보·예측·클래스 대응 기록, 공개 미확인 |
| `experiments/yolo11m_118/results/submission_yolo11s33_yolo11m22_avg_640_B.csv` | 대회 테스트 제출 예측, 외부 재배포 미확인 |


## 포함 자료 및 정리 범위

- README, Git 제외 규칙, 원본 최종 보고서 PDF, 팀원 협업일지 링크.
- 기존 학습·평가·전처리·앙상블·Gradio 코드, 환경 파일 및 테스트.
- 노트북 26개의 기존 코드는 보존했습니다. 실행 출력 605개, 실행 번호 및 공개에 필요 없는 메타데이터를 제거했습니다.
- 실환경 비교의 사진별 예측은 보류했습니다. 기존 집계 CSV와 PNG, 실행 설정은 보존했고 비교 summary.json의 대표 이미지별 항목만 제거했습니다. 수치 자체는 수정하지 않았습니다.
- 원본 보고서 PDF는 30페이지이며 제출 요청본의 내용을 보존했습니다. 65개의 링크 주석(33개 고유 URL)은 비공개 협업 저장소의 이슈·PR 등 내부 참조입니다. 접근 제한이 있을 수 있으므로 공개본의 코드·집계 근거는 현재 저장소 경로를 우선 참고합니다. 보고서에는 팀원 이름이 있으므로 공개에 앞서 팀원의 공개 동의도 확인합니다.
- [실환경 실험 결과](../experiments/realworld_validation/README.md), [43번 재현 코드 및 해시 목록](../reproduction/final43/README.md), [시연](../demo/health_eat/README.md)을 참고하세요.

## 재현에 필요한 별도 자료

| 목적 | 별도 확보할 자료 | 준비 위치 |
| --- | --- | --- |
| 공통 데이터 준비·학습 | 운영진의 허가를 받아 획득한 대회 원본 학습·테스트 이미지와 라벨, 팀 공통 보정·분할 설정 | `data/raw/`, [config 안내](../config/README.md)에서 지정한 경로 |
| 118종 학습 | [AI Hub 경구약제 이미지 데이터](https://www.aihub.or.kr/aihubdata/data/view.do?dataSetSn=576), 팀의 클래스 매핑·데이터셋 분할 및 학습 설정 | `data/external/`, `data/processed/` 및 각 실험 README의 입력 경로 |
| 34·41번 저장 예측 재현 | 허용된 원본 예측 CSV | `ensemble_raw/` ([README](../ensemble_raw/README.md) 참고) |
| 43번 저장 예측 재현 | YOLO·H2·RT 저장 예측 CSV 3개 및 기준 CSV | [43번 코드 전용 폴더](../reproduction/final43/README.md)에 입력을 준비하거나 별도 원본 패키지 사용 |
| 43번 가중치 추론·Gradio | 가중치 4개와 클래스 매핑 2개 및 호환 추론 환경 | 별도 `final_43/` 또는 `reproduction/final43/` |
| 실환경 47장·크롭 17쌍 비교 | 팀이 허용한 촬영 사진·매니페스트·기존 E33 사진별 결과 | `realworld_data/` 및 `experiments/realworld_validation/results/yolo11s_e33/` |
| 실제 가중치 학습·추론 | 개별 실험의 초기 및 학습 체크포인트, 입력 데이터, 선택 이력·중간 산출물 | 각 실험 README의 명시 경로 |

공개본만으로 실행할 수 있는 것은 합성 예제·단위 검증, 집계표 대조와 저장 근거 확인입니다. 전체 학습, 제출 CSV의 완전 복원 및 실제 모델 추론은 위 자료의 승인된 별도 제공이 선행되어야 합니다. 다운로드 URL 또는 가중치를 추정하거나 관련 자료를 임의로 재배포하지 않습니다.

## 43번 별도 패키지 공개 점검

원본 ZIP은 일반 사진·대회 데이터 원본을 포함하지 않지만, 가중치 4개와 `class_map.csv`, `h2_classes.json`, 대회 저장 예측 CSV 3개, 기준 제출 CSV, 코드·노트북 및 해시 목록을 포함합니다. 원본 README가 팀 내부용으로 표시되어 있고, 체크포인트에 학습 PC 경로가 남을 수 있다고 안내합니다.

Drive 파일의 제목과 크기 및 SHA-256은 로컬 원본 ZIP과 일치했습니다. 팀원의 확인에 따르면 링크 보유자가 다운로드할 수 있도록 설정되어 있으며 링크 사용 동의도 확인했습니다. 외부 사용자 권한을 기술적으로 독립 확인할 정보는 반환되지 않았으며, 자료 전체의 공개 재배포 허용 범위는 별도로 확인해야 합니다. 제출용 저장소의 43번 재현 폴더는 코드·요구사항·해시 목록으로 구성합니다. 평가자는 기존 Private 협업 저장소 초대를 수락한 뒤 해당 README 4절의 재현 안내로 패키지에 접근할 수 있습니다. 자료의 공개 재배포 및 다운로드 주소 공개는 별도 허용 범위를 확인한 뒤 결정합니다.

## 평가자 접근 및 자료 공개 범위

- 보고서 내부 링크 65개는 기존 Private 협업 저장소를 가리킵니다. 평가자는 협업 저장소 초대를 수락한 뒤 해당 기록을 열람할 수 있습니다. README에는 제공받은 Notion 협업일지 5개 주소를 유지하며 외부 열람 권한 확인이 필요합니다.
- 패키지 및 대회 데이터에서 파생된 예측·클래스 매핑·파일명 목록은 승인된 별도 자료로 관리합니다.
- 보고서의 내부 참조 링크는 원본 기록으로 보존했습니다. 제출용 README에는 평가자 접근 안내에 필요한 기존 Private 협업 저장소와 해당 README의 주소만 연결하고, 세부 실험 기록은 현재 저장소의 로컬 문서를 참고하도록 정리했습니다.
- 기존 실험 코드, 소스 데이터와 과거 Git 이력은 협업 저장소에서 그대로 보존합니다.

## 포함 파일 목록 (폴더별)

| 폴더 | 파일 수 |
| --- | ---: |
| config | 1 |
| demo | 6 |
| docs | 8 |
| ensemble_raw | 3 |
| experiments | 63 |
| june | 22 |
| notebooks | 2 |
| reproduction | 12 |
| scripts | 16 |
| 저장소 루트 | 4 |
| 합계 | 137 |

## 제출본 검증 결과

- 원본 보고서 30페이지 및 SHA-256 일치, 상대 링크 95개 확인 (최종 재검증).
- Python 소스 47개와 노트북 코드 셀 253개 문법 검사 통과, 노트북 26개 실행 출력 0개.
- 공개 제출본의 내보내기 Python 파일 9개는 빈 주석의 불필요한 공백과 파일 끝 빈 줄만 정리했으며, Python AST가 원본과 같음을 확인했습니다.
- Gradio 단위 테스트 13/13, 공통 평가기 합성 검사, RT-DETR-L 저장 AP 비교 20개 조건, YOLO11s 구조 비교 저장 지표 검증 통과.
- 별도 입력 없이 43번 합성 테스트 4/4 통과. 기존 승인된 로컬 패키지 입력을 읽기 전용으로 참조하여 코드 복사본의 핵심 자료 10개 해시 및 5/5 테스트 통과, 43번 842장·4,305행 CSV SHA-256 일치 확인.
- 별도 로컬 입력으로 34번 4,305행, 41번 4,231행을 임시 출력 경로에서 재현했고 각 기준 SHA-256과 일치했습니다. 예측 원본·생성 CSV는 공개 제출용 폴더에 포함하지 않았습니다.
- 보류한 22개 파일의 경로가 새 Git 제외 규칙에 적용됨을 확인했습니다. 기존 협업 이력 없이 독립 저장소로 초기화하고 검증된 파일만 신규 Private 원격 저장소에 등록했습니다.
- 학습 및 이미지 가중치 재추론은 실행하지 않았습니다. 재현 검증은 저장 예측과 기존 집계 근거를 사용했습니다.

### 최종 제출 전 재검증

- 최종 제출 안내 문서 정리 후 기존 2개 커밋의 전체 파일 객체와 변경된 문서를 검사했습니다. 공개 제출 파일 137개, 노트북 26개(실행 출력 0개), 집계 CSV 25개, 집계 PNG 10개를 확인했습니다.
- 대회 원본 데이터 및 라벨, 가중치, 사진별 예측 CSV, 원본 파일명 목록은 별도 관리하며, 검사한 텍스트에서 인증정보 및 로컬 절대경로 패턴은 발견되지 않았습니다.
- 최종 보고서의 원본 해시와 상대 링크 95개, 협업일지 URL 5개, Gradio 13/13 테스트, 공통 평가기 및 의존성 검증을 확인했습니다. 기존 코드 및 실험 결과는 유지했습니다.
- 원본 패키지 링크 사용 동의와 평가자 접근 안내를 반영했습니다. 공개 재배포 허용 범위는 별도 확인 대상입니다.
