"""영상(또는 웹캠 번호) → 뼈대·상태·2단계 경보를 그린 결과 영상. 프레임을 하나씩 처리하므로 실시간과 같은 방식.

2단계 경보: 바닥 상태(fallen/floor)가 0.75초 이어지면, 도착 0.5초 전 ~ 1초 후의 확률로 판정
  - 낙상 근거(falling+fallen) >= 0.5 x floor 근거 → FALL DETECTED (빨강)
  - 그 외 → PERSON ON FLOOR (주황, 스스로 바닥에 앉거나 누움)
"""
import os
import argparse
from collections import deque

import cv2
import numpy as np
import torch
from ultralytics import YOLO

from sim3d import paths
from sim3d.fall_model import Ensemble, load_model
from sim3d.kpt_seq import features, frames_needed, resample

POSE = os.environ.get("POSE", "yolo11s-pose.pt")   # 검출기 교체용
WEIGHTS = ",".join(str(paths.ROOT / "runs" / "seq" / f"floor_s{s}" / "best.pt") for s in (1, 2, 3))
OUT_DIR = paths.ROOT / "runs" / "demo"
KPT_CONF = 0.3
ALARM_SEC, PRE_SEC, POST_SEC, ALPHA = 0.75, 0.5, 1.0, 0.5
DISPLAY_WIN = 9
FALL_MAX_SEC = 0.0   # falling이 이보다 길면 이미 바닥으로 본다 (0=끔)
NAMES = ["NORMAL", "FALLING", "DOWN", "DOWN"]
COLORS = [(80, 200, 80), (0, 165, 255), (60, 60, 230), (0, 140, 255)]
EVENTS = {"fall": ("FALL DETECTED", (40, 40, 220)), "floor": ("PERSON ON FLOOR", (0, 140, 255))}
SKELETON = [(0, 1), (0, 2), (1, 3), (2, 4), (5, 6), (5, 7), (7, 9), (6, 8), (8, 10),
            (5, 11), (6, 12), (11, 12), (11, 13), (13, 15), (12, 14), (14, 16)]
TIMELINE_H, TIMELINE_STEP = 14, 2


# ---------- 모델 ----------
MIN_VISIBLE = 9   # 이번 프레임에 보이는 관절이 이보다 적으면 판단 보류


def best_person(result):
    if len(result.boxes) == 0:
        return None
    i = int(result.boxes.conf.argmax())
    return (result.boxes.xyxy[i].cpu().numpy(), result.keypoints.xy[i].cpu().numpy(),
            result.keypoints.conf[i].cpu().numpy())


def ready(buffer):
    return len(buffer) == buffer.maxlen and int(buffer[-1][1].sum()) >= MIN_VISIBLE


def class_probs(model, buffer, fps, device):
    if not ready(buffer):
        return None
    items = list(buffer)
    xy, mask = resample(np.stack([b[0] for b in items]), np.stack([b[1] for b in items]), fps)
    with torch.no_grad():
        out = model(torch.from_numpy(features(xy, mask))[None].to(device))
        return (out if isinstance(model, Ensemble) else out.softmax(1))[0].cpu().numpy()


def process_frame(frame, pose, model, buffer, fps, device):
    person = best_person(pose.predict(frame, imgsz=960, conf=0.25, verbose=False)[0])
    if person is None:
        return None, None
    box, xy, conf = person
    buffer.append((xy, conf >= KPT_CONF))
    probs = class_probs(model, buffer, fps, device)
    return (probs, (box, xy, conf >= KPT_CONF)) if probs is not None else (None, None)


# ---------- 2단계 경보 ----------
def is_down(probs, fall_run=0, fps=30):
    if probs is None:
        return False
    cls = int(probs.argmax())
    stuck = FALL_MAX_SEC > 0 and fall_run > round(FALL_MAX_SEC * fps)
    return cls in (2, 3) or (cls == 1 and stuck)


def judge(prob_hist, start, fps):
    seg = np.array(prob_hist[max(0, start - round(PRE_SEC * fps)):])
    return "fall" if seg[:, 1].sum() + seg[:, 2].sum() >= ALPHA * seg[:, 3].sum() else "floor"


def update_event(event, run_len, prob_hist, fps, decide_at):
    if run_len == 0:
        return None
    if run_len == decide_at:
        return judge(prob_hist, len(prob_hist) - run_len, fps)
    return event


# ---------- 화면 표시 안정화 ----------
def shown_state(history):
    recent = [s for s in history[-DISPLAY_WIN:] if s is not None]
    return max(set(recent), key=recent.count) if recent else None


# ---------- 그리기 ----------
def draw_person(frame, box, xy, mask, state):
    color = COLORS[state] if state is not None else (200, 200, 200)
    x1, y1, x2, y2 = box.astype(int)
    cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
    for a, b in SKELETON:
        if mask[a] and mask[b]:
            cv2.line(frame, tuple(xy[a].astype(int)), tuple(xy[b].astype(int)), color, 2)
    for (x, y), m in zip(xy, mask):
        if m:
            cv2.circle(frame, (int(x), int(y)), 3, (255, 255, 255), -1)


def draw_status(frame, state, frame_no, run_len):
    text = f"{NAMES[state] if state is not None else 'NO PERSON'}  #{frame_no}  down x{run_len}"
    color = COLORS[state] if state is not None else (200, 200, 200)
    cv2.putText(frame, text, (10, 58), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 4)
    cv2.putText(frame, text, (10, 58), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)


def draw_banner(frame, event):
    text, color = EVENTS[event]
    cv2.rectangle(frame, (0, 0), (frame.shape[1], 36), color, -1)
    cv2.putText(frame, text, (10, 27), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2)


def draw_timeline(frame, history):
    h, w = frame.shape[:2]
    cv2.rectangle(frame, (0, h - TIMELINE_H), (w, h), (30, 30, 30), -1)
    for i, s in enumerate(history[-(w // TIMELINE_STEP):]):
        color = COLORS[s] if s is not None else (90, 90, 90)
        cv2.rectangle(frame, (i * TIMELINE_STEP, h - TIMELINE_H), ((i + 1) * TIMELINE_STEP, h), color, -1)


# ---------- 입출력 ----------
def open_source(src):
    return cv2.VideoCapture(int(src) if str(src).isdigit() else str(src))


def open_writer(cap, name, fps):
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    size = (int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)))
    path = OUT_DIR / f"{name}.mp4"
    return cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, size), path


def run(src, name):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    pose, model = YOLO(POSE), load_model(WEIGHTS, device)
    cap = open_source(src)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    writer, path = open_writer(cap, name, fps)
    decide_at = max(round(ALARM_SEC * fps), round(POST_SEC * fps))
    buffer, prob_hist, raw_hist, shown_hist = deque(maxlen=frames_needed(fps)), [], [], []
    run_len, event, counts, frame_no = 0, None, {"fall": 0, "floor": 0}, 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        probs, person = process_frame(frame, pose, model, buffer, fps, device)
        prob_hist.append(probs if probs is not None else np.eye(4)[0])
        run_len = run_len + 1 if is_down(probs) else 0
        new_event = update_event(event, run_len, prob_hist, fps, decide_at)
        if new_event and new_event != event:
            counts[new_event] += 1
        event = new_event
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
    cap.release()
    writer.release()
    print(f"[demo] {name}: {frame_no}프레임, 낙상 {counts['fall']}회, 바닥 체류 {counts['floor']}회 → {path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("source", help="영상 파일 경로 또는 웹캠 번호(0)")
    parser.add_argument("--name", default="demo")
    a = parser.parse_args()
    run(a.source, a.name)
