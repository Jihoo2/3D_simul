"""영상(또는 웹캠 번호) → 뼈대·상태·2단계 경보를 그린 결과 영상 (한 사람). 부품은 sim3d(엔진) + fallguard(판단).
다른 스크립트(dv.POSE, dv.WEIGHTS, dv.class_probs 등)가 쓰는 이름은 아래 import로 그대로 내보낸다."""
import argparse
from collections import deque

import cv2
import numpy as np
import torch
from ultralytics import YOLO

from fallguard.alarm import ALARM_SEC, FALL_MAX_SEC, POST_SEC, flush_alarm, is_down, new_alarm, shown_state, step_alarm  # noqa: F401
from fallguard.classify import MIN_VISIBLE, WEIGHTS, class_probs, ready  # noqa: F401
from fallguard.draw import COLORS, NAMES, draw_banner, draw_person, draw_status, draw_timeline  # noqa: F401
from fallguard.model import load_model
from sim3d.kpt_seq import frames_needed
from sim3d.pose import KPT_CONF, POSE, best_person
from sim3d.video_io import OUT_DIR, open_source, open_writer  # noqa: F401


def process_frame(frame, pose, model, buffer, fps, device):
    person = best_person(pose.predict(frame, imgsz=960, conf=0.25, verbose=False)[0])
    if person is None:
        return None, None
    box, xy, conf = person
    buffer.append((xy, conf >= KPT_CONF))
    probs = class_probs(model, buffer, fps, device)
    return (probs, (box, xy, conf >= KPT_CONF)) if probs is not None else (None, None)


def run(src, name):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    pose, model = YOLO(POSE), load_model(WEIGHTS, device)
    cap = open_source(src)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    writer, path = open_writer(cap, name, fps)
    alarm = new_alarm()
    buffer, prob_hist, raw_hist, shown_hist = deque(maxlen=frames_needed(fps)), [], [], []
    run_len, event, counts, frame_no = 0, None, {"fall": 0, "floor": 0}, 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        probs, person = process_frame(frame, pose, model, buffer, fps, device)
        prob_hist.append(probs if probs is not None else np.eye(4)[0])
        run_len = run_len + 1 if is_down(probs) else 0
        started = step_alarm(alarm, run_len, prob_hist, fps)
        if started:
            counts[started] += 1
        event = alarm["event"]
        state = int(probs.argmax()) if probs is not None else None
        raw_hist.append(state)
        shown_hist.append(shown_state(raw_hist) if state is not None else None)
        if person:
            draw_person(frame, *person, shown_hist[-1])
        if event:
            draw_banner(frame, event)
        draw_status(frame, shown_hist[-1], frame_no, run_len)
        draw_timeline(frame, shown_hist)
        writer.write(frame)
        frame_no += 1
    for ev in flush_alarm(alarm, prob_hist, fps):
        counts[ev] += 1
    cap.release()
    writer.release()
    print(f"[demo] {name}: {frame_no}프레임, 낙상 {counts['fall']}회, 바닥 체류 {counts['floor']}회 → {path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("source", help="영상 파일 경로 또는 웹캠 번호(0)")
    parser.add_argument("--name", default="demo")
    a = parser.parse_args()
    run(a.source, a.name)
