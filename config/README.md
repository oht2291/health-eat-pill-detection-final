# 팀 공통 데이터 설정 준비

공개 제출용 저장소에는 원본 이미지·라벨과 원본 파일 식별자가 담긴 공통 보정·분할 JSON을 포함하지 않습니다.

[공통 데이터 세팅 안내](../docs/team-baseline.md)의 절차를 재현하려면 운영진 또는 팀에서 승인한 다음 파일을 기존 이름으로 확보하세요.

- `config/bbox_corrections.json` — 공통 박스 보정값
- `config/train_val_split.json` — 고정 학습·검증·보류 파일 목록
- `config/validation_label_corrections_118.json` — 118종 보정 검증셋을 사용하는 구조 비교 등의 추가 입력

공개본에서는 임의의 분할이나 보정값을 새로 만들지 않았습니다. 원본 설정을 확보한 뒤 저장소 루트에서 `python scripts/setup_team.py`를 실행하세요.
