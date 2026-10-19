# sentrix-features

ML과 백엔드가 같이 쓰는 feature 계산 라이브러리.

> 프로젝트 기준 문서: `sentrix-collection` 저장소의 `sentrix-project-context.md`, 진행 상황: `docs/MILESTONES.md` (2026-10-20 Transfer 예정).

학습(`sentrix-ml`)과 실시간 진단(`sentrix-core`)이 **같은 코드로** feature를 계산하게 하는 패키지다.
학습 때와 서비스 때 입력이 달라지는 문제(training-serving skew)를 막는 것이 목적이다.

## 범위

- 30초 window / 10초 stride 생성 (half-open, 경계 규칙)
- node feature: CPU/limit, throttling, 메모리/limit, 요청률, 오류율, 지연 p50/p90(p99 선택), Ready 비율, 재시작
- edge feature: 호출률, 오류율, 지연 p50/p90
- 같은 run baseline 기준 robust 변화량(중앙값·IQR, 미래 데이터 금지)
- 관측 mask: observed / missing / forward_filled / insufficient_sample_count
- 금지 feature 검사: 서비스 이름·ID, Pod/컨테이너 ID, run·pair ID, 반복·fold, 절대 시각, phase, onset, Chaos 상태

계약 문서: `sentrix-collection`의 `campaigns/linux-v1/feature-schema.yaml`.

## 사용 방식

두 저장소가 git 태그로 버전을 고정해 설치한다(예: `pip install git+https://github.com/Sentrix-Final/sentrix-features@v0.1.0`).
feature 정의를 바꾸면 버전을 올리고, 데이터셋·모델에 그 버전을 기록한다.
