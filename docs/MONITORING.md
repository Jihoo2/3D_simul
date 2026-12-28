# 모니터링 (산업안전 앱)

쓰러짐 경보는 앱 기능이다. 이 문서의 지표는 **감지 시스템이 살아 있고 실시간을 따라가는지**를 보는 운영 지표다.
서버가 멈추거나 처리가 밀리면 쓰러짐을 놓치므로, 산업안전 서비스에서는 운영 알림이 필수다.

## 구조
카메라 → 산업안전 앱(:8100, /metrics) ← Prometheus(:9190, 5초마다 수집) → Grafana(:3100) → Discord 운영 알림
- 서버와 분석 worker가 한 프로세스 → 지표 파일 하나(`apps/safety/metrics.py`), 다중 프로세스 설정 불필요
- 포트 9190·3100: 같은 PC의 다른 실습(9090·3000)과 충돌하지 않게

## 지표
| ID | 지표 이름 | 뜻 | 측정 위치 |
|---|---|---|---|
| M01 | safety_running, safety_source_up, safety_reconnects_total, safety_worker_errors_total | 분석 중, 입력 연결, 재연결 횟수, 오류 중단 횟수 | worker `run_safe()` `run()` `reconnect()` |
| M02 | safety_frames_total, safety_fps | 처리 프레임 수, 처리 FPS | worker `record_frame()` |
| M03 | safety_stage_seconds{stage} | 구간 시간: sr(고해상도 변환) · pose(검출·추적) · judge(판정·경보) · view3d(화면 3D·그리기) · total | worker `record_stages()` `record_frame()` |
| M04 | safety_display_delay_seconds | 화면 지연 = 지연 버퍼 길이 ÷ min(처리 FPS, 원본 FPS) (설계값 0.7초) | worker `record_frame()` |
| M05 | safety_people, safety_sr_on | 추적 인원, 고해상도 변환 켜짐 | worker `record_stages()` |
| M06 | safety_alarms_total{level}, safety_clips_total{outcome} | 경보 건수(fall·floor), 클립 저장 성공·실패 | worker `emit_alarm()`, clips `write_mp4()` |

judge와 view3d를 나눈 이유: 화면용 3D가 판정 속도를 잡아먹지 않는지 숫자로 확인하려고.

## 의사코드
    run()
        시작 → running = 1
        프레임 읽기 실패(카메라) → source_up = 0, 재연결 +1
        프레임 읽기 성공 → source_up = 1
        process() 끝 → 프레임 +1, fps, total 시간, 화면 지연 기록
        오류로 멈춤 → 오류 +1 / 종료 → running = 0, fps = 0
    process()
        고해상도 변환 시간 → sr
        검출·추적 시간 → pose
        사람마다 판정·경보 시간 누적 → judge
        검출 이후 전체 − judge → view3d
    emit_alarm() → 경보 level +1
    write_mp4() → 저장 성공/실패 +1

## 규칙
- label에 사람 ID·시간처럼 계속 늘어나는 값을 넣지 않는다
- 실험은 데모 영상과 IP 카메라로만 한다. 최종 시험 데이터(final_test)는 쓰지 않는다
- Discord Webhook URL은 Grafana에만 넣는다 (저장소·문서·캡처 금지)

## 실행
    # 서버 전용 터미널: 0.0.0.0으로 띄워야 Docker의 Prometheus가 접속 가능 (127.0.0.1이면 connection refused)
    cd ~/3D_simul && conda activate yolo && PYTHONPATH=src:. uvicorn apps.safety.server:app --host 0.0.0.0 --port 8100
    # 작업 터미널: Prometheus·Grafana (최초 1회 monitoring/.env에 GRAFANA_ADMIN_PASSWORD=... 작성, 저장소에 올리지 않음)
    docker compose -f monitoring/compose.yaml up -d
    # 끄기 (데이터 유지)
    docker compose -f monitoring/compose.yaml stop
- Prometheus 수집 상태: http://localhost:9190/targets (prometheus·safety 모두 UP)
- Grafana: http://localhost:3100 → Dashboards → 3D_simul → 3D_simul 산업안전 모니터링
- 대시보드 수정: scripts/build_dashboard.py를 고치고 실행 → 10초 안에 자동 반영

## 문제 해결
| 현상 | 원인 | 해결 |
|---|---|---|
| safety DOWN, connection refused | uvicorn이 127.0.0.1로 실행됨 | --host 0.0.0.0으로 다시 실행 |
| p95가 버킷 경계값(예: 99 ms)에 붙음 | 버킷 간격이 넓어 칸 안에서 비율로 추정 | metrics.py BUCKETS를 실제 값 근처로 촘촘히 |
| 패널이 비어 있음 | 분석 중이 아니거나 1분이 지남 (rate[1m]) | 분석 실행 중에 확인 |

## 운영 알림 (4단계)
- 규칙과 연락처는 파일로 자동 등록: monitoring/grafana/provisioning/alerting/rules.yml, contact.yml (화면에서는 수정 불가, 파일이 원본)
- 웹후크 주소는 monitoring/.env의 DISCORD_WEBHOOK_URL에만 둔다. 등록 확인: curl로 응답 코드 200

| 규칙 | 조건 | 지속 | 근거 |
|---|---|---|---|
| 앱 서버 다운 | up{job="safety"} < 1 | 30초 | 감지 자체가 멈춤 |
| 카메라 끊김 | safety_running × (1 − safety_source_up) > 0 | 10초 | 재연결 대기 3초보다 충분히 길게 |
| 화면 지연 큼 | 1분 평균 화면 지연 > 1.5초 (분석 중일 때만) | 바로 | 정상 0.72~1.1초 (RESULTS 26) |
| 처리 FPS 저하 | 처리 FPS < 10 (분석 중일 때만) | 30초 | 정상 최저 약 16fps (RESULTS 26) |

- 분석을 멈추면 화면 지연 값이 마지막 값으로 남으므로 "분석 중일 때만" 조건을 붙임
- 평가 10초, 첫 알림 대기 5초, 같은 알림 반복 4시간, RESOLVED는 Group interval(5분) 주기라 늦게 올 수 있음

## 문제 해결 (알림)
| 현상 | 원인 | 해결 |
|---|---|---|
| Firing인데 Discord 메시지 없음, 로그에 404 | 웹후크 주소가 잘못됨 (붙여넣기 중복으로 175자) | 새 웹후크로 교체, curl 응답 200 확인 |
| 주소를 고친 뒤에도 안 옴 | 404는 복구 불가 오류로 처리되어 같은 알림을 다시 안 보냄 | 원인을 복구해 Normal로 돌린 뒤 다시 실험 |
| 메시지 링크가 localhost:3000 | Grafana 기본 주소 | GF_SERVER_ROOT_URL=http://localhost:3100 |
| RESOLVED에 A=-1, NoData로 표시 | 메시지가 나갈 때 분석이 이미 끝나 데이터가 없음 | 규칙의 History 탭에서 실제 해제 시각과 값을 확인 |

## 알림 검증 방법
| 규칙 | 장애 만들기 | 결과 |
|---|---|---|
| 앱 서버 다운 | 서버 터미널에서 Ctrl+C | RESULTS 27 |
| 카메라 끊김 | 휴대폰 IP Webcam 서버 중지 | RESULTS 27 |
| 화면 지연 큼, 처리 FPS 저하 | PYTHONPATH=src:. python scripts/test_alert_slow.py (약 5분) | RESULTS 31 |
