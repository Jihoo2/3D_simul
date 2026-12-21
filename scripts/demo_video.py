"""영상(또는 웹캠 번호) → 뼈대 + 상태 + 경보를 그린 결과 영상. 프레임을 하나씩 처리하므로 실시간과 같은 방식."""
import argparse
from collections import deque

import cv2
import numpy as np
import torch
from ultralytics import YOLO

from sim3d import paths
from sim3d.fall_model import FallGRU
from sim3d.kpt_seq import features, frames_needed, resample

POSE = "yolo11s-pose.pt"
WEIGHTS = paths.ROOT / "runs" / "seq" / "exp3_no_furniture_adl" / "best.pt"
OUT_DIR = paths.ROOT / "runs" / "demo"
KPT_CONF = 0.3
ALARM_SEC = 0.75   # fallen이 0.75초 이어지면 경보
NAMES = ["NORMAL", "CAUTION", "FALLEN"]
COLORS = [(80, 200, 80), (0, 165, 255), (60, 60, 230)]
SKELETON = [(0, 1), (0, 2), (1, 3), (2, 4), (5, 6), (5, 7), (7, 9), (6, 8), (8, 10),
            (5, 11), (6, 12), (11, 12), (11, 13), (13, 15), (12, 14), (14, 16)]
TIMELINE_H, TIMELINE_STEP = 14, 2
DISPLAY_WIN = 9   # 화면 표시만 최근 9프레임 다수결 (경보 판단은 원래 출력 사용)


# ---------- 모델 ----------
def load_classifier(device):
    model = FallGRU().to(device)
    model.load_state_dict(torch.load(WEIGHTS, map_location=device)["state"])
    return model.eval()


def best_person(result):
    if len(result.boxes) == 0:
        return None
    i = int(result.boxes.conf.argmax())
    return (result.boxes.xyxy[i].cpu().numpy(), result.keypoints.xy[i].cpu().numpy(),
            result.keypoints.conf[i].cpu().numpy())


def padded(buffer, n):
    items = list(buffer)
    return [items[0]] * (n - len(items)) + items


def classify(model, buffer, fps, device):
    items = padded(buffer, buffer.maxlen)
    xy, mask = resample(np.stack([b[0] for b in items]), np.stack([b[1] for b in items]), fps)
    with torch.no_grad():
        return int(model(torch.from_numpy(features(xy, mask))[None].to(device)).argmax(1))


# ---------- 경보 ----------
def update_run(run, state):
    return run + 1 if state == 2 else 0


# ---------- 화면 표시 안정화 ----------
def shown_state(history):
    recent = [s for s in history[-DISPLAY_WIN:] if s is not None]
    return max(set(recent), key=recent.count) if recent else None


# ---------- 그리기 ----------
def draw_person(frame, box, xy, mask, state):
    color = COLORS[state]
    x1, y1, x2, y2 = box.astype(int)
    cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
    for a, b in SKELETON:
        if mask[a] and mask[b]:
            cv2.line(frame, tuple(xy[a].astype(int)), tuple(xy[b].astype(int)), color, 2)
    for (x, y), m in zip(xy, mask):
        if m:
            cv2.circle(frame, (int(x), int(y)), 3, (255, 255, 255), -1)


def draw_status(frame, state, frame_no, run):
    text = f"{NAMES[state] if state is not None else 'NO PERSON'}  #{frame_no}  fallen x{run}"
    cv2.putText(frame, text, (10, 58), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 4)
    cv2.putText(frame, text, (10, 58), cv2.FONT_HERSHEY_SIMPLEX, 0.7,
                COLORS[state] if state is not None else (200, 200, 200), 2)


def draw_banner(frame):
    cv2.rectangle(frame, (0, 0), (frame.shape[1], 36), (40, 40, 220), -1)
    cv2.putText(frame, "FALL DETECTED", (10, 27), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2)


def draw_timeline(frame, history):
    h, w = frame.shape[:2]
    recent = history[-(w // TIMELINE_STEP):]
    cv2.rectangle(frame, (0, h - TIMELINE_H), (w, h), (30, 30, 30), -1)
    for i, s in enumerate(recent):
        color = COLORS[s] if s is not None else (90, 90, 90)
        cv2.rectangle(frame, (i * TIMELINE_STEP, h - TIMELINE_H), ((i + 1) * TIMELINE_STEP, h), color, -1)


# ---------- 입출력 ----------
def open_source(src):
    return cv2.VideoCapture(int(src) if str(src).isdigit() else str(src))


def open_writer(cap, name):
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    alarm_run = max(1, round(ALARM_SEC * fps))
    size = (int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)))
    path = OUT_DIR / f"{name}.mp4"
    return cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, size), path


def process_frame(frame, pose, model, buffer, fps, device):
    person = best_person(pose.predict(frame, imgsz=960, conf=0.25, verbose=False)[0])
    if person is None:
        return None, None
    box, xy, conf = person
    buffer.append((xy, conf >= KPT_CONF))
    return classify(model, buffer, fps, device), (box, xy, conf >= KPT_CONF)


def run(src, name):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    pose, model = YOLO(POSE), load_classifier(device)
    cap = open_source(src)
    writer, path = open_writer(cap, name)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    alarm_run = max(1, round(ALARM_SEC * fps))
    buffer, history, shown_history, run_len, alarms, frame_no = deque(maxlen=frames_needed(fps)), [], [], 0, 0, 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        state, person = process_frame(frame, pose, model, buffer, fps, device)
        new_run = update_run(run_len, state)
        alarms += int(new_run == alarm_run)
        run_len = new_run
        history.append(state)
        shown = shown_state(history) if state is not None else None
        shown_history.append(shown)
        if person:
            draw_person(frame, *person, shown)
        if run_len >= alarm_run:
            draw_banner(frame)
        draw_status(frame, shown, frame_no, run_len)
        draw_timeline(frame, shown_history)
        writer.write(frame)
        frame_no += 1
    cap.release()
    writer.release()
    print(f"[demo] {name}: {frame_no}프레임, 경보 {alarms}회 → {path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("source", help="영상 파일 경로 또는 웹캠 번호(0)")
    parser.add_argument("--name", default="demo")
    a = parser.parse_args()
    run(a.source, a.name)
