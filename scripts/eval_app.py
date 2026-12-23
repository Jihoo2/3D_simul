"""앱 그대로 평가: 데모·웹과 같은 사람별 파이프라인(추적·판단 보류·ID 이어 붙이기·2단계 경보)을
CAUCAFall 100개 영상에 돌려 [two]와 같은 표로 낸다. 화면 그리기만 뺐다.
사용: python scripts/eval_app.py [--sr auto|off|x4v3]   열화 영상은 DEGRADE=240 (작은 영상 그대로 앱에 넣음)"""
import argparse
import os
from functools import lru_cache

import cv2
import torch
from ultralytics import YOLO

import eval_caucafall as base
import eval_caucafall_seq as seq
from eval_two_level import report, tally
from fallguard.alarm import flush_alarm
from fallguard.classify import WEIGHTS
from fallguard.model import load_model
from fallguard.person import FILL_GAPS, new_person, tick_missing, update_person
from sim3d.enhance import SR_EVERY, load_sr, resolve_sr, upscale_frame
from sim3d.pose import POSE, rescue_lost, rotate_on, tracked_people
from fallguard.person import ROT_STATE, is_falling
from sim3d.track import TRACKER, forget_old, get_person, lost_pid

DEGRADE = os.environ.get("DEGRADE")
JPEG_QUALITY = 60


def shrink(img, height):
    h, w = img.shape[:2]
    small = cv2.resize(img, (round(w * height / h), height), interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode(".jpg", small, [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY])
    return cv2.imdecode(buf, cv2.IMREAD_COLOR)


def read_frames(folder):
    cap, out = cv2.VideoCapture(str(next(folder.glob("*.avi")))), []
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        out.append(shrink(frame, int(DEGRADE)) if DEGRADE else frame)
    cap.release()
    return out


@lru_cache(maxsize=None)
def cached_sr(name, device):
    return load_sr(name, device)


def video_events(folder, model, device, sr_mode):
    frames, fps = read_frames(folder), seq.video_fps(folder)
    sr_name = resolve_sr(sr_mode, frames[0].shape[0])
    sr = cached_sr(sr_name, device) if sr_name else None
    pose, people, events = YOLO(POSE), {}, set()
    for i, frame in enumerate(frames):
        big = upscale_frame(sr, frame, i) if sr else frame
        found = tracked_people(pose.track(big, imgsz=960, conf=0.25, persist=True, tracker=TRACKER, verbose=False)[0])
        lost = lost_pid(people, i, fps) if rotate_on(sr_name) and not found else None   # 회전 재검출 (저해상도에서만)
        if lost is not None and (not ROT_STATE or is_falling(people[lost])):   # [B] 넘어지던 사람만
            found = rescue_lost(pose, big, lost, people[lost]["box"])
            if found:
                print(f"[rot] {folder.parent.name}/{folder.name} {i}")   # 진단: 어느 영상에서 회복했는지
        active = {f[0] for f in found}
        for pid, box, xy, conf in found:
            p = get_person(people, pid, box, i, fps, active, lambda: new_person(fps))
            p["box"] = box
            ev = update_person(p, xy, conf, model, fps, device, None, i)
            if ev:
                events.add(ev)
        events.update(tick_missing(people, active, fps))
        forget_old(people, i, fps)
    for p in people.values():
        events.update(flush_alarm(p["alarm"], p["probs"], fps))
    return events, sr_name


def main(sr_mode):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, table, used = load_model(WEIGHTS, device), {}, set()
    for folder in base.videos():
        events, sr_name = video_events(folder, model, device, sr_mode)
        tally(table, folder.name, events)
        used.add(sr_name or "끔")
    print(f"[app] 입력 {'열화 ' + DEGRADE if DEGRADE else '원본'}, 고해상도 변환 {sorted(used)} (SR_EVERY={SR_EVERY}), 빈 프레임 채우기 {FILL_GAPS}")
    report("app", table)


_video_events = video_events


def video_events(folder, model, device, sr_mode):
    """[진단] LIST_VIDEOS=1이면 영상별 판정 결과를 한 줄씩 출력 (판정 자체는 그대로)."""
    ev = _video_events(folder, model, device, sr_mode)
    if os.environ.get("LIST_VIDEOS") == "1":
        print(f"[vid] {folder.parent.name}/{folder.name} → {ev}")
    return ev


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--sr", default="auto")
    main(parser.parse_args().sr)
