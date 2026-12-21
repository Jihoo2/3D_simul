"""여러 사람 데모: ByteTrack으로 사람마다 ID를 붙이고, 사람별로 버퍼·상태·2단계 경보를 따로 관리한다.
판단 로직(분류·2단계 판정·그리기)은 demo_video.py의 함수를 그대로 쓴다."""
import argparse
from collections import deque

import cv2
import torch
from ultralytics import YOLO

import demo_video as dv
from sim3d.fall_model import load_model
from sim3d.kpt_seq import frames_needed

FORGET_SEC = 2.0
TRACKER = "bytetrack.yaml"


# ---------- 사람별 상태 ----------
def new_person(fps):
    return {"buffer": deque(maxlen=frames_needed(fps)), "probs": [], "raw": [], "shown": [], "run": 0, "event": None, "last": 0}


def tracked_people(result):
    if result.boxes.id is None:
        return []
    ids = result.boxes.id.int().cpu().tolist()
    return [(pid, result.boxes.xyxy[i].cpu().numpy(), result.keypoints.xy[i].cpu().numpy(),
             result.keypoints.conf[i].cpu().numpy()) for i, pid in enumerate(ids)]


def update_person(p, xy, conf, model, fps, device, decide_at, frame_no):
    p["buffer"].append((xy, conf >= dv.KPT_CONF))
    probs = dv.class_probs(model, p["buffer"], fps, device)
    p["probs"].append(probs)
    p["run"] = p["run"] + 1 if dv.is_down(probs) else 0
    new = dv.update_event(p["event"], p["run"], p["probs"], fps, decide_at)
    started = new if new and new != p["event"] else None
    p["event"] = new
    p["raw"].append(int(probs.argmax()))
    p["shown"].append(dv.shown_state(p["raw"]))
    p["last"] = frame_no
    return started


def forget_old(people, frame_no, fps):
    limit = round(FORGET_SEC * fps)
    for pid in [k for k, v in people.items() if frame_no - v["last"] > limit]:
        del people[pid]


def worst_event(people):
    events = {p["event"] for p in people.values()}
    return "fall" if "fall" in events else ("floor" if "floor" in events else None)


# ---------- 그리기 ----------
def draw_label(frame, box, pid, p):
    state = p["shown"][-1]
    x1, y1 = box[:2].astype(int)
    text = f"ID {pid} {dv.NAMES[state]}" + (f" [{p['event'].upper()}]" if p["event"] else "")
    cv2.putText(frame, text, (x1, max(y1 - 8, 50)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 4)
    cv2.putText(frame, text, (x1, max(y1 - 8, 50)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, dv.COLORS[state], 2)


# ---------- 실행 ----------
def run(src, name):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    pose, model = YOLO(dv.POSE), load_model(dv.WEIGHTS, device)
    cap = dv.open_source(src)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    writer, path = dv.open_writer(cap, name, fps)
    decide_at = max(round(dv.ALARM_SEC * fps), round(dv.POST_SEC * fps))
    people, counts, ids_seen, frame_no = {}, {"fall": 0, "floor": 0}, set(), 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        result = pose.track(frame, imgsz=960, conf=0.25, persist=True, tracker=TRACKER, verbose=False)[0]
        for pid, box, xy, conf in tracked_people(result):
            p = people.setdefault(pid, new_person(fps))
            ids_seen.add(pid)
            started = update_person(p, xy, conf, model, fps, device, decide_at, frame_no)
            if started:
                counts[started] += 1
            dv.draw_person(frame, box, xy, conf >= dv.KPT_CONF, p["shown"][-1])
            draw_label(frame, box, pid, p)
        forget_old(people, frame_no, fps)
        event = worst_event(people)
        if event:
            dv.draw_banner(frame, event)
        writer.write(frame)
        frame_no += 1
    cap.release()
    writer.release()
    print(f"[multi] {name}: {frame_no}프레임, 사람 ID {len(ids_seen)}개, 낙상 {counts['fall']}회, "
          f"바닥 체류 {counts['floor']}회 → {path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("source", help="영상 파일 경로 또는 웹캠 번호(0)")
    parser.add_argument("--name", default="multi")
    a = parser.parse_args()
    run(a.source, a.name)
