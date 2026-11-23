# sentrix-features

모델이 학습할 때 사용한 특징 계산을 온라인 분석에서도 재사용하는 Python 패키지다.
Python3.11, pandas2.2.3, numpy1.26 계열을 사용한다. 형제 sentrix-ml 저장소와 함께 사용한다.

```sh
pip install -e .
python -m unittest discover -s tests
```

## 구현 범위

`sentrix_features.compute_window`는 정규화된 원본 DataFrame 3개와 명시적 정상 기준 구간을 받아
모델의 ranking18개·detection58개 특징을 계산한다.
- metrics: t(Unix초), service, signal, value. 5초 간격, 중복 없음.
- spans: t, dur_s(초), service, parent_service, parent_dur_s, err, parent_err.
- logs: t, service, err. 경고 이상 level 또는 명시적 error를 학습 규칙대로 변환한다.
- [start,end)는30초이며 시작/끝은10초 격자. 기준 구간은 분석 시작 이전의300초 이상이다.
- 기준 구간 안에 완전히 포함되는30초 창을10초 간격으로 만들어 median/IQR를 계산한다.
- 학습 때의 고정 후보11개 서비스 전체를 사용한다. 임의 MSA 서비스명 적용은 지원하지 않는다.
- 대상 창에서 표본이 1~3개인 신호가 있거나 전체 대상 지표가 없으면 판정을 보류한다. 기준 창에서는 1~3개인 서비스·신호의 통계만 중앙값/IQR 계산에서 제외한다. 해당 창의 다른 신호와 다른 유효 창은 사용한다.
- 각 서비스의 cpu_cores/cpu_limit_ratio/mem_limit_ratio는 기준선 유효 창4개 이상 필요하다.
  이는 이번 온라인 입력 품질 정책이며 학습 feature 정의를 바꾸지 않는다.
- 심각도를 모르는 로그도 발생 건수에 포함한다. 해당 줄을 포함한 서비스·창의 오류율은 결측으로 두고 집계한다.
- 미래 표본은 기준선 계산에 들어가지 않는다. 정상 여부는 호출자가 명시적으로 확인해야 한다.

`frozen/compute.py`, `frozen/schema.py`는 sentrix-ml commit
2368513b4e221d8e077d6812f5c6b37eebdfc186의 학습 구현을 보존했다.
compute.py의 import 경로만 패키지 내부로 변경했다. 원본 파일 해시는 provenance.json에 기록했고
테스트가 원본 내용과 변경 범위를 검증한다. **ML 저장소 자체의 import 경로는 변경하지 않았다.**
따라서 현재 학습은 원본을 사용하고 서버는 내용 동등성을 확인한 패키지 사본을 사용한다.
다음 재학습 전에는 ML도 이 버전을 의존하도록 전환해야 한다.

5개 테스트가 원본 학습 함수 결과와18개·58개 모든 특징을 대조하고,
기준선 결측·부분 표본·미래 데이터·미수집0대체 방지·중복/알 수 없는 서비스를 검증한다.
온라인 저장소 조회는 모델 서버 telemetry.py가 담당한다.


## 호출 경로 통계 (2026-11-23)

`finish_window(..., return_edges=True)`는 결과에 `edges`를 추가한다. 평소(기준) 구간에서 client p90이 관측된
호출 경로마다 현재 구간의 `calls`, `err`, `p90`과 기준 구간 p90·err 중앙값(`base_p90`, `base_err`)이다.
값은 고정 `compute.node_features`의 edge 배열 그대로이며, sentrix-ml `evaluation/edge_rank.py`의 기준과 같다.
기본값(`return_edges=False`)의 결과는 바뀌지 않는다.
