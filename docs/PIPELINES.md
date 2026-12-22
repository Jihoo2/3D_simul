# 산업안전 앱 — 버튼별 파이프라인 (초안)

> 초안은 Claude 작성. ✍ 표시는 지후가 정하거나 추가할 부분.
> 함수 이름은 docs/ARCHITECTURE.md 기준.

## 0. 공통 구조
- 서버: FastAPI 하나 (apps/safety/server.py). 분석은 서버의 **백그라운드 작업 1개**가 계속 돈다.
- 실시간 데이터(프레임·관절·상태·경보): **WebSocket `/ws`** — 서버 → 브라우저로 계속 흐름
- 한 번씩 오가는 것(입력 선택, 시작/정지, 설정, 경보 조회·판정): **REST `/api/...`**
- 저장: SQLite `data/app/alarms.db` + 경보 클립 `data/app/clips/*.mp4`

WebSocket 메시지 (서버 → 브라우저, 프레임마다)

    {"type": "frame", "jpg": "<base64>", "fps": 21.7, "latency_ms": 46, "sr": "x4v3",
     "people": [{"id": 1, "state": "DOWN", "box": [...], "kpts": [[x, y, 보임], ...], "event": "fall"}]}

경보가 새로 생길 때 한 번

    {"type": "alarm", "id": 12, "level": "fall", "person": 1, "time": "14:32:08"}

## ① 이 입력 사용 (입력·설정 탭)
- 브라우저: 카드 선택 표시. 웹캠이면 장치 번호, IP면 주소, 파일이면 업로드
- API: `POST /api/source` {"kind": "webcam" | "ip" | "file", "value": 0 | "rtsp://..." | "업로드 파일 이름"}
  - 파일은 먼저 `POST /api/upload` (multipart) → 서버가 `data/app/uploads/`에 저장하고 이름을 돌려줌
- 서버: 값만 저장 (아직 열지 않음). IP는 "연결 테스트" 버튼에서만 `open_source` → 한 프레임 읽고 닫음
- 돌아오는 것: {"ok": true, "width": 320, "height": 240, "fps": 25} → 화면에 해상도 표시, 자동 변환 켜질지 미리 보여 줌 (`resolve_sr`)
- 실패: 연결 실패 / 파일 형식 오류 → 카드에 빨간 안내
- ✍ 웹캠을 **서버가 직접 여는 방식**(같은 PC 전제)으로 시작한다. 서버와 브라우저가 다른 PC라면? (브라우저가 카메라를 열어 프레임을 보내야 함)

## ② 분석 시작
- 브라우저: 모니터링 탭으로 이동, WebSocket `/ws` 연결
- API: `POST /api/start`
- 서버 (백그라운드 작업 시작):

        cap = open_source(입력)
        sr = load_sr(resolve_sr(설정.sr_mode, 세로 크기))      # 버튼 ③이 바꾸면 다음 프레임부터 반영
        people = {}
        반복 (프레임마다):
            big = upscale(sr, frame) 또는 frame
            found = tracked_people(pose.track(big))             # 좌표는 원본 크기로 되돌림
            사람마다:
                p = get_person(people, ...)                       # 끊긴 ID 이어 붙이기
                started = update_person(p, ...)                   # 상태 확률 → 2단계 경보
                started 있으면 → 경보 저장 (④·⑤에서 사용) + {"type": "alarm"} 전송
            forget_old(people)
            프레임에 그리기 → JPEG → {"type": "frame"} 전송
            최근 5초 프레임은 링 버퍼에 보관 (클립용)
        파일이면 끝에서 flush_alarm

- 돌아오는 것: 프레임 메시지 (초당 약 20회), 경보 메시지
- 실패: 입력 끊김 → 3초마다 다시 연결 시도, 화면에 "연결 끊김"
- ✍ 화면으로 보내는 영상 크기: 원본 그대로? (240px이면 작음) 변환된 큰 화면? (보기엔 좋지만 전송량 증가)
- ✍ 브라우저가 느려서 메시지가 쌓이면? (오래된 프레임은 버리고 최신만 보내기)

## ③ 고해상도 변환 자동 / 켬 / 끔
- 브라우저: 버튼 표시 바꿈
- API: `PUT /api/settings` {"sr_mode": "auto" | "x4v3" | "off"}
- 서버: 설정 값만 바꿈 → 분석 루프가 다음 프레임에서 `resolve_sr` 다시 계산, 처음 켤 때만 `load_sr` (약 1초)
- 돌아오는 것: 프레임 메시지의 "sr" 값과 처리 속도(fps) 변화
- ✍ 변환을 켜서 fps가 크게 떨어지면 자동으로 끌까? 아니면 경고만?

## ④ 낙상 배너 확인 (모니터링 탭)
- 브라우저: 배너 숨김
- API: `POST /api/alarms/{id}/ack`
- 서버: 경보 행에 `ack_at`(확인 시각) 기록. 분석은 계속됨
- 돌아오는 것: 경보 기록 탭의 "확인 대기" 수 감소
- ✍ 확인 안 하면? (일정 시간 뒤 소리·알림 반복?) / 확인한 사람 이름도 남길까?

## ⑤ 클립 재생 (경보 기록 탭)
- 경보가 생길 때 서버가 미리 해 두는 일: 링 버퍼의 **경보 전 5초** + 이후 **5초**를 모아 `clips/{id}.mp4` 저장
- 브라우저: 표의 재생 버튼 → 오른쪽 패널의 영상 플레이어
- API: `GET /api/alarms/{id}/clip` (mp4 파일)
- 돌아오는 것: 영상 + 판정 근거(바닥 도착 전후 확률 합, `judge`에 쓴 값)
- ✍ 클립 길이 5초+5초면 충분할까? 개인정보(얼굴)는 어떻게? (보관 기간, 흐림 처리)

## ⑥ 정탐 / 오탐
- 브라우저: 버튼 → 판정 표시로 바뀜. 오탐이면 사유 입력칸
- API: `POST /api/alarms/{id}/verdict` {"verdict": "tp" | "fp", "note": "무릎 꿇고 작업"}
- 서버: 경보 행에 verdict, note, 판정 시각 저장
- 돌아오는 것: 요약 카드의 **현장 정밀도** = 정탐 / (정탐 + 오탐) 다시 계산 (`GET /api/stats`)
- ✍ 오탐 사유를 자유 입력 대신 선택지로? (예: 작업 자세, 물건 줍기, 앉기, 기타) → 나중에 합성데이터로 보강할 상황 목록이 됨

## 저장 구조 (SQLite `alarms` 표)

| 열 | 내용 |
|---|---|
| id | 경보 번호 |
| time | 발생 시각 |
| source | 입력 (IP 카메라 1, 웹캠, 업로드 파일 이름) |
| person | 사람 ID |
| level | fall / floor |
| floor_sec | 바닥 지속 시간 (갱신) |
| fall_score, floor_score | 판정 근거 (`judge`의 두 합) |
| clip | 클립 파일 경로 |
| ack_at | 배너 확인 시각 |
| verdict, note, verdict_at | 정탐/오탐, 사유, 판정 시각 |

## 화면 안에서만 끝나는 버튼 (서버 호출 없음)
- 탭 이동, 3D 캐릭터 정면/위/측면 시점, 필터(기간·등급·입력·판정)는 `GET /api/alarms`의 조회 조건으로만 사용
