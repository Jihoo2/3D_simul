"""누운·넘어지는 사람 검출 비교: 입력 크기·검출 문턱·모델 크기별 (진단 전용).
사용: python scripts/compare_detect.py 영상 시작프레임 끝프레임"""
import sys
import time

import cv2
import numpy as np
from ultralytics import YOLO

import demo_video as dv

SETTINGS = [("s", 960, 0.25), ("s", 1280, 0.25), ("s", 960, 0.10),
            ("s", 1280, 0.10), ("m", 960, 0.25), ("m", 1280, 0.10)]


def weights(size):
    return dv.POSE if size == "s" else "yolo11m-pose.pt"


def read_frames(src, start, end):
    cap, frames, i = cv2.VideoCapture(src), [], 0
    while i <= end:
        ok, frame = cap.read()
        if not ok:
            break
        if i >= start:
            frames.append(frame)
        i += 1
    cap.release()
    return frames


def measure(model, frames, imgsz, conf):
    model.predict(frames[0], imgsz=imgsz, conf=conf, verbose=False)
    found, vis, multi, t = 0, [], 0, time.time()
    for frame in frames:
        r = model.predict(frame, imgsz=imgsz, conf=conf, verbose=False)[0]
        if len(r.boxes):
            found += 1
            i = int(r.boxes.conf.argmax())
            vis.append(int((r.keypoints.conf[i] >= dv.KPT_CONF).sum()))
        multi += len(r.boxes) > 1
    ms = (time.time() - t) / len(frames) * 1000
    return found, float(np.mean(vis)) if vis else 0.0, multi, ms


def run(src, start, end):
    frames = read_frames(src, start, end)
    print(f"[det] {src} {start}~{end} ({len(frames)}프레임), 기본 모델 {dv.POSE}")
    print("[det] 모델 입력  문턱   검출프레임  보이는관절  2명이상  ms/프레임")
    for size, imgsz, conf in SETTINGS:
        found, vis, multi, ms = measure(YOLO(weights(size)), frames, imgsz, conf)
        print(f"[det]  {size}   {imgsz:4d}  {conf:.2f}  {found:4d}/{len(frames):<4d}   {vis:5.1f}     {multi:4d}    {ms:6.1f}")


if __name__ == "__main__":
    run(sys.argv[1], int(sys.argv[2]), int(sys.argv[3]))
