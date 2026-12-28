# 3D_simul — 3D 합성데이터로 학습한 산업안전 쓰러짐 감지

CCTV·카메라 영상에서 **넘어진 사람을 찾아 경보를 울리는 웹 앱**입니다.
실제로 넘어지는 영상은 구하기 어려워서, 영상 속 동작을 3D로 옮기고 가상 카메라로 다시 찍어 **학습 데이터를 직접 만들었습니다.**

<!-- 앱 화면: docs/media/app_monitoring.png -->

## 핵심 결과

| 입력 | 낙상 감지 🔴 | 일상 동작 오경보 🔴 |
|---|---|---|
| 원본 720×480 | **49 / 50** | 2 / 50 |
| 저해상도(세로 240) + 고해상도 변환 | **46 / 50** | 1 / 50 |

- 평가: CAUCAFall 실제 영상 100개를 **앱과 같은 코드**로 처리 ([RESULTS 20](docs/RESULTS.md))
- 이 데이터는 학습에 쓰지 않았지만 **모델과 규칙을 고를 때 사용한 개발용**이라 실제보다 좋게 나온 숫자입니다.

### 처음 보는 데이터로 한 번만 잰 최종 시험

| 데이터 | 낙상 감지 🔴 | 일상 동작 오경보 🔴 |
|---|---|---|
| Le2i (커피룸·집, 세로 180~240) | **83 / 96** (86%) | 5 / 31 (16%) |
| URFD (실내, 640×480) | **5 / 30** (17%) | 5 / 40 (12%) |

- 실행 전에 채점 규칙과 합격 기준을 커밋했고, **기준을 넘지 못했습니다** (네 기준 중 하나만 통과). URFD에서 놓친 이유는 두 가지였습니다: 카메라가 낮아 **넘어진 사람이 화면에서 잘리면 판단을 미루는 규칙**, 그리고 넘어진 직후 끝나는 짧은 영상 ([RESULTS 39~40](docs/RESULTS.md))
- 넘어진 사람이 가려졌을 때 보이는 부위로 판단하는 규칙도 시험했지만, 미리 정한 기준에 못 미쳐 넣지 않았습니다 ([RESULTS 41](docs/RESULTS.md)).
- **카메라 설치 조건**: 바닥 전체와 넘어진 사람의 온몸이 화면에 들어오도록 높은 곳에서 내려다보게 설치해야 합니다. 낮고 가까운 카메라에서는 놓치는 낙상이 많습니다.

## 주요 기능

- **2단계 경보**: 넘어져서 바닥에 있으면 🔴 낙상, 스스로 앉거나 누우면 🟠 바닥 체류
- **실시간 화면**: 웹캠·IP 카메라·영상 파일 입력, 여러 사람 추적, 3D 캐릭터가 동작을 따라 함
- **경보 기록**: 전후 5초 클립, 판정 근거, 확인한 사람, 정탐·오탐 표시
- **저해상도 대응**: 작은 영상은 자동으로 고해상도 변환 후 분석
- **운영 모니터링**: 처리 속도·화면 지연·카메라 연결을 관찰하고 이상이 있으면 Discord로 알림

## 전체 흐름

```mermaid
flowchart LR
    subgraph 학습["① 합성데이터로 학습"]
        A[실제 동작 영상] --> B[GVHMR<br/>3D 동작 추출]
        B --> C[MPFB 캐릭터<br/>리타게팅·보정]
        C --> D[3D 관절]
        M[CMU 모캡<br/>줍기·무릎 꿇기 등] --> D
        D --> E[가상 카메라로 투영<br/>2D 관절 + 상태 라벨]
        E --> G[GRU 3개 앙상블]
    end
    subgraph 앱["② 산업안전 앱"]
        V[카메라·영상] --> S[저해상도면<br/>고해상도 변환]
        S --> P[YOLO11s-pose<br/>사람·관절 검출, 추적]
        P --> J[최근 1초 관절로<br/>상태 판단]
        J --> K[🔴 낙상 / 🟠 바닥 체류]
        K --> W[웹 화면·경보 기록]
    end
    subgraph 운영["③ 모니터링"]
        X[Prometheus] --> Y[Grafana] --> Z[Discord 알림]
    end
    G --> J
    W -. /metrics .-> X
```

## 문제를 이렇게 풀었습니다

| 문제 | 알아낸 것 | 해결 | 결과 |
|---|---|---|---|
| 합성 **이미지**로 YOLO를 학습하자 실제 사람을 못 찾음 (검출 98.7 → 26%) | 겉모습 차이 때문에 실제 사람을 잊음 | 사람 찾기는 기존 모델에 맡기고, 합성 **관절 움직임**만 학습 | 낙상 23 → 49/50, 오경보 22 → 2/50 |
| 바닥에 앉는 동작을 낙상으로 판단 | 자세만 보고 붙인 라벨이 원인 | '스스로 바닥'을 따로 라벨링하고 2단계 경보로 분리 | 낙상 49/50 유지, 오경보 1/50 |
| 저해상도에서 낙상을 놓침 (23/50) | 누운 사람의 검출이 무너짐 | 고해상도 변환 → 앱 방식 평가 → 회전 재검출 | 37 → 43 → 46/50 |
| 변환을 켜면 실시간을 못 따라감 (16fps) | 결과를 CPU로 옮기며 약 13ms 낭비 | 계산을 GPU에서 끝내고 전송 (픽셀 동일) | 21fps |
| 감지가 멈춰도 아무도 모름 | 쓰러짐 경보와 별개로 운영 알림이 필요 | 알림 4종을 만들고 **실제 장애를 일으켜 검증** | 처리 저하를 1분 안에 감지 |

행마다 평가 방식과 모델 버전이 다르므로 숫자는 같은 행 안에서만 비교합니다. 채택하지 않은 실험과 이유까지 [RESULTS.md](docs/RESULTS.md)에 남겼습니다.

## 실행

환경: WSL2 Ubuntu, RTX 3060 12GB, Python 3.11

```bash
conda create -y -n yolo python=3.11 && conda activate yolo
pip install -r requirements-yolo.txt

# 앱 → http://localhost:8100
PYTHONPATH=src:. uvicorn apps.safety.server:app --host 0.0.0.0 --port 8100

# 모니터링 → Grafana http://localhost:3100 (monitoring/.env 설정은 docs/MONITORING.md)
docker compose -f monitoring/compose.yaml up -d
```

> 학습된 가중치와 데이터는 용량과 라이선스 때문에 저장소에 없습니다. 복제만으로는 앱이 실행되지 않으며, `runs/`와 `models/sr/`에 가중치가 필요합니다. 학습 방법은 [RESULTS.md](docs/RESULTS.md)를 참고하세요.

평가 재현:

```bash
PYTHONPATH=src:. python scripts/eval_app.py --sr auto              # 원본
DEGRADE=240 PYTHONPATH=src:. python scripts/eval_app.py --sr auto  # 저해상도
```

## 폴더 구조

```
src/sim3d/       공통 엔진: 검출·추적·고해상도 변환·3D 변환·Blender 합성
src/fallguard/   쓰러짐 판단: GRU 분류기, 2단계 경보
apps/safety/     산업안전 웹 앱 (FastAPI + WebSocket + Three.js)
monitoring/      Prometheus·Grafana·Discord 알림 설정
scripts/         학습·평가·측정·알림 검증
docs/            설계와 실험 기록
```

| 문서 | 내용 |
|---|---|
| [RESULTS](docs/RESULTS.md) | 실험 결과와 채택·기각 이유 |
| [ARCHITECTURE](docs/ARCHITECTURE.md) | 코드 구조와 한 프레임의 흐름 |
| [PIPELINES](docs/PIPELINES.md) | 화면 버튼별 동작과 API |
| [MONITORING](docs/MONITORING.md) | 지표, 알림 기준, 문제 해결 |
| [STAGE1](docs/STAGE1.md) | 영상 → 3D 캐릭터 리타게팅 상세 |
| [issues](docs/issues.md) | 리타게팅에서 겪은 문제와 해결 |
| [ROADMAP](docs/ROADMAP.md) · [진행기록](docs/진행기록.md) | 계획과 현재 상태 |

## 한계

- 카메라 쪽으로 미끄러져 눕는 자세는 2D 관절만으로 서 있는 모습과 구분하기 어렵습니다. 바닥 평면을 추정해 해결할 계획입니다.
- 세로 360 입력은 낙상 42/50으로 약합니다. 세로 480 이상을 권장합니다.
- 저해상도 변환을 켜면 21fps로, 25fps 영상을 완전히 따라가지는 못합니다.

## 다음 단계

모캡 앱: 마커 없이 영상만으로 관절 데이터를 뽑아 캐릭터에 적용하고 BVH·FBX로 내보내기

## 데이터·라이선스

비상업 포트폴리오입니다. GMDCSA-24와 CAUCAFall(CC BY 4.0), CMU 모캡, GVHMR·SMPL(연구용) 등을 사용했습니다. 출처와 조건은 [DATA_SOURCES](docs/DATA_SOURCES.md)에 있습니다.
