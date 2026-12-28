"""운영 알림 검증: 처리가 느려지는 장애를 일으켜 '화면 지연 큼'·'처리 FPS 저하' 알림을 확인한다 (docs/MONITORING.md).
장애 = 큰 영상(800×600)에 고해상도 변환을 강제로 켬 (설정 실수 상황). 앱 코드는 바꾸지 않는다.
순서: 정상(auto → 변환 꺼짐) → 장애(x4v3) → 복구(auto). 앱 서버와 Prometheus·Grafana를 켜 둔 상태에서 실행.
실행: python scripts/test_alert_slow.py"""
import argparse
import time

import cv2

from apps.safety.config import UPLOAD_DIR
from measure_app import api, read_metrics, setup
from sim3d import paths

SRC = paths.ROOT / "data" / "demo_src" / "lecture_4.mp4"
NAME = "alert_slow.mp4"
SIZE, HEAD, TOTAL, FPS = (800, 600), 75, 6000, 25   # 앞 3초(넘어지기 전)만 왕복 반복 → 쓰러짐 경보가 안 쌓이게


def read_head():
    cap, frames = cv2.VideoCapture(str(SRC)), []
    while len(frames) < HEAD:
        ok, frame = cap.read()
        if not ok:
            break
        frames.append(cv2.resize(frame, SIZE, interpolation=cv2.INTER_CUBIC))
    cap.release()
    if not frames:
        raise SystemExit(f"영상을 못 읽음: {SRC}")
    return frames


def make_video():
    frames = read_head()
    loop = frames + frames[::-1]
    out = cv2.VideoWriter(str(UPLOAD_DIR / NAME), cv2.VideoWriter_fourcc(*"mp4v"), FPS, SIZE)
    for i in range(TOTAL):
        out.write(loop[i % len(loop)])
    out.release()


def set_sr(mode):
    api("PUT", "/api/settings", {"sr_mode": mode})


def show(label):
    m = read_metrics()
    fps, delay = m[("safety_fps", ())], m[("safety_display_delay_seconds", ())]
    print(f"{time.strftime('%H:%M:%S')}  {label}  FPS {fps:5.1f}  화면 지연 {delay:4.2f}s", flush=True)


def phase(label, mode, sec):
    set_sr(mode)
    print(f"--- {time.strftime('%H:%M:%S')} {label} 시작 (변환 {mode}, {sec}초)", flush=True)
    end = time.time() + sec
    while time.time() < end:
        time.sleep(min(10, sec))
        if not api("GET", "/api/status")["running"]:
            raise SystemExit("분석이 멈춤 — 서버 터미널의 오류를 확인하세요")
        show(label)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--normal", type=int, default=30)
    ap.add_argument("--fault", type=int, default=120)
    ap.add_argument("--recover", type=int, default=100)
    a = ap.parse_args()
    if api("GET", "/api/status")["running"]:
        raise SystemExit("이미 분석 중이에요. 앱에서 정지한 뒤 다시 실행하세요")
    make_video()
    setup(NAME, "auto")
    api("POST", "/api/start")
    try:
        phase("정상", "auto", a.normal)
        phase("장애", "x4v3", a.fault)
        phase("복구", "auto", a.recover)
    finally:
        set_sr("auto")
        api("POST", "/api/stop")
    print("끝. Discord에서 FIRING 2개 → RESOLVED 2개를 확인하세요 (RESOLVED는 5분쯤 늦을 수 있음)")


if __name__ == "__main__":
    main()
