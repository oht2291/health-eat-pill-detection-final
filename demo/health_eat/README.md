# Health Eat · 경구약제 검출 시연

팀 최종 제출 43번 앙상블로 사진 한 장에서 학습 클래스 118종에 대한 후보 박스를 표시합니다. 결과 표에는 검증된 클래스 매핑의 품목 코드와 confidence를 표시하고, 일치하는 로컬 메타데이터가 있으면 약품명도 표시합니다. Confidence는 품목 일치 확률을 보장하지 않으며, 실제 복약 판단에 사용할 수 없습니다.

## 로컬 실행

팀에서 받은 `final_43` 폴더에 `scripts/`와 모델 파일·클래스 매핑이 든 `models/`가 있어야 합니다. 기존 conda `pill`의 Python 3.11, 해당 장치에 맞는 PyTorch·Torchvision, Ultralytics 등 추론 환경을 사용합니다.

공개 제출용 저장소 루트에서 실행합니다. 별도 공개 링크로 배포되지 않은 모델·입력은 팀 또는 운영진의 승인된 경로로 준비합니다. Gradio가 없다면 기존 패키지 버전을 제약 조건으로 고정한 뒤 설치합니다.

**Windows (PowerShell)**

```powershell
conda activate pill
$constraints = Join-Path ([IO.Path]::GetTempPath()) ("health-eat-pill-" + [guid]::NewGuid() + ".txt")
python -m pip freeze | Where-Object { $_ -match '^[\w.-]+==' } | Set-Content -Encoding utf8 $constraints
python -m pip install -c $constraints -r demo/health_eat/requirements.txt
python -m pip check
```

**Mac (터미널)**

```bash
conda activate pill
constraints="$(mktemp)"
python -m pip freeze | grep -E '^[[:alnum:]_.-]+==' > "$constraints"
python -m pip install -c "$constraints" -r demo/health_eat/requirements.txt
python -m pip check
```

`../final_43`은 패키지가 저장소와 나란히 있을 때의 예입니다. 다른 위치라면 `--package`에 실제 폴더 경로를 전달하세요. 공개 [43번 코드 전용 폴더](../../reproduction/final43/README.md)에 필요한 입력을 별도 준비했다면 `--package reproduction/final43`을 사용합니다.

```powershell
python -m demo.health_eat.app --package "../final_43" --device auto
```

브라우저에서 [http://127.0.0.1:7860](http://127.0.0.1:7860)을 열고 사진을 업로드하세요. 최소 confidence 기본값은 0.25입니다. 값을 바꾼 뒤 **검출 시작**을 다시 누르면 새 기준이 반영됩니다. **초기화**는 입력, 결과, 표, 지표를 지우고 기준을 0.25로 되돌립니다. 서버 종료는 터미널에서 Ctrl+C를 누릅니다.

### 장치 선택과 발표 전 준비

`--device auto`(기본값)는 팀 패키지의 기존 장치 선택 함수로 CUDA → MPS → CPU 순서로 사용 가능한 장치를 선택합니다. `--device cuda`, `--device mps`, `--device cpu`로 직접 지정할 수 있으며, 명시한 장치를 사용할 수 없으면 실행 오류를 표시합니다. 서버 로그에서 실제 선택된 장치를 확인하세요.

CUDA·CPU·MPS 실기기에서 사진 시연을 검증했습니다. 2026-12-21 Mac에서 커밋 `fd4414b`를 실행했을 때 `auto → mps / mps / FP32`로 로드되고 confidence 기준 변경도 확인되었습니다. 상세 사례와 검증 범위는 [VALIDATION.md](VALIDATION.md)를 참고하세요.

첫 추론에는 모델별 예측기의 초기 설정이 포함되어 느릴 수 있습니다. 팀원의 RTX 4070 Ti 검증에서는 첫 추론 13.732초, 동일 사진의 두 번째 추론 0.105초였습니다(장치와 입력에 따라 달라질 수 있음). 발표·녹화 전에 서버를 시작하고 샘플 사진을 한 번 업로드해 검출을 마친 뒤 초기화하세요. 실제 시연 전까지 서버를 유지하면 같은 모델 객체를 재사용합니다.

### 약품명 표시

모델의 `class_map.csv`에서 YOLO 순번과 원본 숫자 품목 코드의 대응을 검증합니다. 약품명은 다음 로컬 메타데이터에서 읽습니다.

- 팀 공통 `data/processed/team_baseline/train_annotations.json`, `validation_annotations.json`의 `categories.id`와 `categories.name`.
- AI Hub `data/external/labels/*_조합.tar` 내부 라벨의 `images.dl_name`. `dl_mapping_code`, `drug_N`, 라벨 상위 폴더의 품목 코드가 모두 일치하는 기록만 사용합니다.

기본값은 저장소 또는 `final_43` 옆의 `health-eat-pill-detection/data`에서 이 파일들을 찾습니다. 다른 위치라면 `--metadata <팀 COCO JSON 또는 라벨 tar 경로>`를 필요한 만큼 지정합니다. 메타데이터가 없으면 품목 코드와 confidence가 표시되고, 일부 코드만 확인된 경우 확인되지 않은 약품명 셀은 비워 둡니다. 이름이 충돌하는 코드도 비워 둡니다. 모델 가중치에 맞춰 **118종**의 코드만 허용하며, 품목명은 후보 코드의 메타데이터 이름입니다.

## 실행 흐름

- `load_detector()`는 서버 시작 시 팀 패키지에서 장치를 선택하고 `PillDetector`를 한 번 만든 뒤 모델 파라미터가 FP32인지 확인합니다.
- `build_app()`은 업로드·검출·초기화 이벤트를 연결합니다. GPU 요청과 결과 초기화는 순서대로 처리합니다.
- `detect_image()`는 `batch([image], competition=False, threshold=...)`로 사진 1장을 처리합니다. 패키지의 결합과 최종 confidence 필터를 사용합니다. 표의 추론 시간은 선택 장치의 동기화로 감싼 이 호출의 경과 시간입니다.
- `draw_predictions()`는 패키지가 반환한 좌표·품목 코드·confidence로 표시용 복사본에 큰 라벨과 이중 대비 테두리를 그립니다.
- `product_names.py`는 확인된 모델 클래스 코드와 로컬 메타데이터가 일치하는 품목명만 반환합니다.
- `launch()`는 `127.0.0.1`과 `share=False`로 실행하며 분석 전송과 외부 글꼴을 사용하지 않습니다. Gradio의 업로드 및 미리보기 캐시는 로컬 임시 폴더에 생성될 수 있습니다.

## 테스트

```powershell
python -m unittest discover -s demo/health_eat -v
```

테스트는 기존 콜백·렌더링·업로드 회귀 검증과 장치 선택, 품목명 코드 검증 및 이름이 없을 때의 표시를 확인합니다. 실제 브라우저와 장치별 실행 기록은 [로컬 검증 결과](VALIDATION.md)에 정리했습니다.
