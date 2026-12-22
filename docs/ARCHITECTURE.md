# 코드 구조

같은 공통 엔진 위에 앱 두 개(산업안전, 모캡)를 만든다. **앱은 엔진을 가져다 쓰기만 하고, 엔진은 앱을 모른다.**

    src/sim3d/       공통 엔진 (낙상 개념 없음)
    src/fallguard/   산업안전 판단 라이브러리 — 평가 스크립트와 웹 앱이 같은 판정 코드를 씀
    apps/safety/     산업안전 웹 서버·화면 (9단계)
    apps/mocap/      모캡 앱 (10단계)
    scripts/         실험·평가·데모 CLI (부품을 조립만 함)

## src/sim3d — 공통 엔진
| 파일 | 하는 일 | 주요 함수 |
|---|---|---|
| `pose.py` | YOLO 결과 → 사람(박스·관절 17점·신뢰도) | `best_person`, `tracked_people`, `POSE`, `KPT_CONF` |
| `track.py` | ID별 기록, 끊긴 ID 이어 붙이기, 오래 안 보인 사람 잊기 | `base_person`, `get_person`, `find_lost`, `forget_old` |
| `enhance.py` | 고해상도 변환(Real-ESRGAN x4v3), 자동 모드 판단 | `resolve_sr`, `load_sr`, `upscale` |
| `video_io.py` | 영상·웹캠 열기, 결과 영상 저장 | `open_source`, `open_writer` |
| `draw.py` | 색을 받아 박스·뼈대 그리기, 변환 표시 | `draw_skeleton`, `draw_sr_badge` |
| `kpt_seq.py` | 관절 1초 창: fps 맞춤, 정규화 특징 | `resample`, `features`, `frames_needed` |
| `capture.py` | IP 카메라 녹화 | — |
| `blender/` | 합성데이터 생성기 | `synth_render.py` |

## src/fallguard — 산업안전 판단
| 파일 | 하는 일 | 주요 함수 |
|---|---|---|
| `model.py` | GRU 분류기, 시드 앙상블 | `FallGRU`, `Ensemble`, `load_model` |
| `classify.py` | 관절 1초 버퍼 → 상태 확률(normal/falling/fallen/floor), 판단 보류 | `class_probs`, `ready`, `WEIGHTS` |
| `alarm.py` | 2단계 경보(바닥 0.75초 → 도착 전후 1.5초로 낙상/바닥 체류) | `is_down`, `judge`, `update_event`, `shown_state` |
| `person.py` | 추적 기록에 경보 필드를 붙이고 프레임마다 갱신 | `new_person`, `update_person`, `worst_event` |
| `draw.py` | 상태 색·이름, 경보 배너, 상태 띠, 라벨 | `draw_person`, `draw_banner`, `draw_label` |

## 한 프레임의 흐름 (demo_multi 기준)
1. `video_io.open_source` → 프레임
2. `enhance.resolve_sr` → 저해상도면 `upscale`
3. YOLO `track` → `pose.tracked_people` (좌표를 원본 크기로 되돌림)
4. `track.get_person` → 사람 기록 (끊긴 ID는 이어 붙임)
5. `fallguard.person.update_person` → `classify.class_probs` → `alarm.update_event`
6. `fallguard.draw` → 화면, `track.forget_old`

## 알려진 정리 과제
- `scripts/eval_two_level.py`는 판정(`judge`)을 따로 구현하고 있음 → `fallguard.alarm`으로 통일 예정
- `scripts/eval_caucafall_seq.py`의 `POSE`도 `sim3d.pose`로 통일 예정
