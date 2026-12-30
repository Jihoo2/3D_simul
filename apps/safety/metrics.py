"""산업안전 앱 운영 지표 (Prometheus). 시간 단위: 초.
서버와 분석 worker가 한 프로세스라 기본 레지스트리 하나로 충분하다 (Celery 다중 프로세스 설정 불필요).
지표 ID(M01~M06)는 docs/MONITORING.md와 같다. label에는 사람 ID처럼 계속 늘어나는 값을 넣지 않는다."""
from prometheus_client import Counter, Gauge, Histogram

STAGES = ("sr", "pose", "judge", "view3d", "total")   # 고해상도 변환 · 사람 검출 · 판정 · 화면(3D·그리기) · 프레임 전체
LEVELS = ("urgent", "fall", "floor")                  # 경보 단계 (fallguard.alarm, floor_watch)
BUCKETS = (.001, .0025, .005, .01, .02, .033, .04, .05, .06, .07, .08, .09, .1, .125, .15, .2, .3, .5, 1, 2)   # .033 = 30fps, .04 = 25fps 한계. p95가 정확하려면 실제 값 근처를 촘촘히

RUNNING = Gauge("safety_running", "M01 분석 중이면 1")
SOURCE_UP = Gauge("safety_source_up", "M01 입력(카메라·파일)을 읽고 있으면 1")
RECONNECTS = Counter("safety_reconnects_total", "M01 입력 끊김 → 재연결 시도 횟수")
ERRORS = Counter("safety_worker_errors_total", "M01 분석이 오류로 멈춘 횟수")
FRAMES = Counter("safety_frames_total", "M02 처리한 프레임 수")
FPS = Gauge("safety_fps", "M02 처리 FPS (이동 평균)")
STAGE = Histogram("safety_stage_seconds", "M03 구간별 처리시간", ["stage"], buckets=BUCKETS)
DELAY = Gauge("safety_display_delay_seconds", "M04 화면 지연 (지연 버퍼 길이 ÷ 처리 FPS)")
PEOPLE = Gauge("safety_people", "M05 이번 프레임에 추적 중인 사람 수")
SR_ON = Gauge("safety_sr_on", "M05 고해상도 변환이 켜져 있으면 1")
ALARMS = Counter("safety_alarms_total", "M06 경보 건수", ["level"])
CLIPS = Counter("safety_clips_total", "M06 경보 클립(mp4) 저장 결과", ["outcome"])

for _s in STAGES:          # 첫 프레임 전에도 0을 보여 주려고 미리 만든다
    STAGE.labels(_s)
for _l in LEVELS:
    ALARMS.labels(_l)
for _o in ("success", "failure"):
    CLIPS.labels(_o)


def set_running(on):
    RUNNING.set(1 if on else 0)


def set_source_up(on):
    SOURCE_UP.set(1 if on else 0)


def count_reconnect():
    RECONNECTS.inc()


def count_error():
    ERRORS.inc()


def count_frame():
    FRAMES.inc()


def set_fps(rate):
    FPS.set(rate)


def observe_stage(stage, seconds):
    STAGE.labels(stage).observe(max(0.0, seconds))


def set_delay(seconds):
    DELAY.set(seconds)


def set_people(n):
    PEOPLE.set(n)


def set_sr(on):
    SR_ON.set(1 if on else 0)


def count_alarm(level):
    ALARMS.labels(level).inc()


def count_clip(ok):
    CLIPS.labels("success" if ok else "failure").inc()
