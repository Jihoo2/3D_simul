"""여러 사람 데모: ByteTrack으로 사람마다 ID를 붙이고, 사람별로 버퍼·상태·2단계 경보를 따로 관리한다.
판단 로직(분류·2단계 판정·그리기)은 demo_video.py의 함수를 그대로 쓴다."""
import argparse
from collections import deque

import cv2
import numpy as np
import torch
from ultralytics import YOLO

import demo_video as dv
from sim3d.fall_model import load_model
from sim3d.enhance import load_sr, resolve_sr, upscale
from sim3d.kpt_seq import frames_needed

FORGET_SEC = 2.0
TRACKER = "bytetrack.yaml"
WAIT_COLOR = (160, 160, 160)
STITCH_SEC = 1.0    # 끊긴 지 이 시간 안에
STITCH_DIST = 1.0   # 마지막 박스 대각선 길이 안에서 새 ID가 나타나면 같은 사람으로 이어 붙인다


# ---------- 사람별 상태 ----------
def new_person(fps):
    return {"buffer": deque(maxlen=frames_needed(fps)), "probs": [], "raw": [], "shown": [], "run": 0, "fall_run": 0, "label": None, "box": None, "event": None, "last": 0}


def box_center(box):
    return np.array([(box[0] + box[2]) / 2, (box[1] + box[3]) / 2])


def box_diag(box):
    return float(np.hypot(box[2] - box[0], box[3] - box[1]))


def find_lost(people, box, frame_no, fps, active):
    limit, best, best_d = round(STITCH_SEC * fps), None, None
    for pid, p in people.items():
        if pid in active or p["box"] is None or not 0 < frame_no - p["last"] <= limit:
            continue
        d = float(np.linalg.norm(box_center(box) - box_center(p["box"])))
        if d <= STITCH_DIST * box_diag(p["box"]) and (best_d is None or d < best_d):
            best, best_d = pid, d
    return best


def get_person(people, pid, box, frame_no, fps, active):
    if pid in people:
        return people[pid]
    old = find_lost(people, box, frame_no, fps, active)
    if old is not None:
        print(f"[stitch] 프레임 {frame_no}: ID {pid} → 기존 ID {people[old]['label']}로 이어 붙임")
        people[pid] = people.pop(old)
    else:
        people[pid] = new_person(fps)
        people[pid]["label"] = pid
    return people[pid]


def tracked_people(result):
    if result.boxes.id is None:
        return []
    ids = result.boxes.id.int().cpu().tolist()
    return [(pid, result.boxes.xyxy[i].cpu().numpy(), result.keypoints.xy[i].cpu().numpy(),
             result.keypoints.conf[i].cpu().numpy()) for i, pid in enumerate(ids)]


def update_person(p, xy, conf, model, fps, device, decide_at, frame_no):
    p["buffer"].append((xy, conf >= dv.KPT_CONF))
    p["last"] = frame_no
    probs = dv.class_probs(model, p["buffer"], fps, device)
    if probs is None:
        p["shown"].append(None)
        return None
    p["probs"].append(probs)
    p["fall_run"] = p["fall_run"] + 1 if int(probs.argmax()) == 1 else 0
    p["run"] = p["run"] + 1 if dv.is_down(probs, p["fall_run"], fps) else 0
    new = dv.update_event(p["event"], p["run"], p["probs"], fps, decide_at)
    started = new if new and new != p["event"] else None
    p["event"] = new
    p["raw"].append(int(probs.argmax()))
    p["shown"].append(dv.shown_state(p["raw"]))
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
    name, color = ("WAIT", WAIT_COLOR) if state is None else (dv.NAMES[state], dv.COLORS[state])
    text = f"ID {pid} {name}" + (f" [{p['event'].upper()}]" if p["event"] else "")
    org = (x1, max(y1 - 8, 50))
    cv2.putText(frame, text, org, cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 4)
    cv2.putText(frame, text, org, cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)


def draw_sr_badge(frame, sr_name):
    text = f"SR {sr_name}"
    x = frame.shape[1] - 10 - cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)[0][0]
    cv2.putText(frame, text, (x, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 3)
    cv2.putText(frame, text, (x, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 0), 1)


# ---------- 실행 ----------
def run(src, name, sr_name=None):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    pose, model = YOLO(dv.POSE), load_model(dv.WEIGHTS, device)
    cap = dv.open_source(src)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    sr_name = resolve_sr(sr_name, int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)))
    sr = load_sr(sr_name, device) if sr_name else None
    print(f"[multi] 고해상도 변환: {sr_name or '끔'}")
    writer, path = dv.open_writer(cap, name, fps)
    decide_at = max(round(dv.ALARM_SEC * fps), round(dv.POST_SEC * fps))
    people, counts, ids_seen, frame_no = {}, {"fall": 0, "floor": 0}, set(), 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        big = upscale(sr, frame) if sr else frame
        result = pose.track(big, imgsz=960, conf=0.25, persist=True, tracker=TRACKER, verbose=False)[0]
        k = frame.shape[1] / big.shape[1]
        found = [(pid, box * k, xy * k, conf) for pid, box, xy, conf in tracked_people(result)]
        active = {f[0] for f in found}
        for pid, box, xy, conf in found:
            p = get_person(people, pid, box, frame_no, fps, active)
            p["box"] = box
            ids_seen.add(p["label"])
            started = update_person(p, xy, conf, model, fps, device, decide_at, frame_no)
            if started:
                counts[started] += 1
            if p["shown"][-1] is not None:
                dv.draw_person(frame, box, xy, conf >= dv.KPT_CONF, p["shown"][-1])
            draw_label(frame, box, p["label"], p)
        forget_old(people, frame_no, fps)
        event = worst_event(people)
        if event:
            dv.draw_banner(frame, event)
        if sr:
            draw_sr_badge(frame, sr_name)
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
    parser.add_argument("--sr", default="auto", help="auto(세로 360px 미만이면 켬) / x4v3(항상) / off")
    a = parser.parse_args()
    run(a.source, a.name, a.sr)
