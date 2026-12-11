# SentriX Features

[SentriX 전체 소개](https://github.com/seNNTRIX) · [시스템 아키텍처](https://github.com/seNNTRIX/.github/blob/main/docs/architecture.md) · [검증 결과](https://github.com/seNNTRIX/.github/blob/main/docs/validation.md)

학습과 온라인 추론이 같은 관측값에서 같은 특징을 계산하도록 만든 Python 패키지입니다. 정규화된 메트릭·span·로그를 받아 서비스 순위용 18개 특징과 환경 탐지용 58개 특징을 만듭니다.

## 계산 흐름

```mermaid
flowchart LR
  M[metrics DataFrame] --> W[30초 분석 창]
  S[spans DataFrame] --> W
  L[logs DataFrame] --> W
  B[승인된 과거 정상 구간] --> R[기준 창 median / IQR]
  W & R --> F[고정 특징 함수]
  F --> N[서비스 상대 특징 18개]
  F --> D[환경 집계 특징 58개]
  F --> E[선택: 호출 경로 통계]
```

서비스마다 CPU와 지연의 평소 수준이 다르므로, 서비스 순위에는 정상 기준선 대비 변화를 사용합니다. 기준선은 과거 정상 구간만 사용합니다. 수집하지 못한 값을 정상 상태의 0으로 바꾸지 않습니다.

## 설치와 검증

Python 3.11 이상을 사용합니다.

```sh
python3.11 -m venv .venv
. .venv/bin/activate
pip install -e .
python -m unittest discover -s tests
```

학습 원본 대조 테스트를 위해 [`sentrix-ml`](https://github.com/seNNTRIX/sentrix-ml)을 형제 경로에 둡니다. 의존성은 [`pyproject.toml`](pyproject.toml)에 정의되어 있습니다.

## 입력 계약

| 입력 | 열 |
|---|---|
| metrics | `t`, `service`, `signal`, `value` |
| spans | `t`, `dur_s`, `service`, `parent_service`, `parent_dur_s`, `err`, `parent_err` |
| logs | `t`, `service`, `err` |

`t`는 Unix 초, 지연은 초 단위입니다. 지표는 5초 간격이고 중복이 없어야 합니다. 분석 창은 `[start, end)`의 30초이며 시작·끝은 10초 격자입니다. 정상 기준 구간은 대상 창 이전의 300초 이상입니다.

`sentrix_features.compute_window`가 입력을 검증하고 특징을 계산합니다. 단계별 계산에서 `finish_window(..., return_edges=True)`를 사용하면 호출 수·오류율·지연과 기준 구간 통계를 함께 반환합니다. 온라인 저장소 조회는 모델 서버의 책임입니다.

## 품질 검사

- 대상 신호에 1–3개 표본만 있거나 전체 대상 지표가 없으면 판정을 보류합니다.
- CPU·메모리 기준선에 필요한 서비스별 유효 창 수를 검사합니다.
- 심각도를 모르는 로그도 건수에는 포함하되 오류율은 결측으로 전달합니다.
- 미래 데이터, 중복, 알 수 없는 서비스와 불완전한 기준 구간을 검사합니다.

현재 스키마는 학습 당시 후보 서비스 11개를 사용합니다. 대시보드의 관측 가능 서비스 필터와 모델 후보 스키마는 서로 다른 개념입니다. 임의 MSA의 서비스명을 그대로 입력하는 범용 어댑터는 아닙니다.

## 학습 구현과의 동등성

`sentrix_features/frozen/`은 `sentrix-ml` 커밋 `2368513b4e221d8e077d6812f5c6b37eebdfc186`의 계산 함수를 보존한 사본입니다. 패키지 내부 import 경로 변경과 원본 해시는 `provenance.json`에 기록했습니다. 테스트는 학습 원본과 18개·58개 특징 결과를 대조합니다.

현재 학습은 ML 저장소의 원본, 온라인 추론은 이 패키지를 사용합니다. 다음 재학습에서는 학습 코드도 같은 패키지 버전에 의존하도록 통일할 필요가 있습니다.
