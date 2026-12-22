"""여러 사람 데모: ByteTrack으로 사람마다 ID를 붙이고, 사람별로 버퍼·상태·2단계 경보를 따로 관리한다.
부품은 sim3d(엔진: 검출·추적·변환·그리기) + fallguard(판단). 다른 스크립트가 쓰는 이름(dm.*)은 그대로 내보낸다."""
import argparse

import cv2
import torch
from ultralytics import YOLO

from fallguard.alarm import ALARM_SEC, POST_SEC, flush_alarm
from fallguard.classify import WEIGHTS
from fallguard.draw import WAIT_COLOR, draw_banner, draw_label, draw_person  # noqa: F401
from fallguard.model import load_model
from fallguard.person import new_person, tick_missing, update_person, worst_event
from sim3d.draw import draw_sr_badge
from sim3d.enhance import load_sr, resolve_sr, upscale
from sim3d.pose import KPT_CONF, POSE, tracked_people
from sim3d.track import (FORGET_SEC, STITCH_DIST, STITCH_SEC, TRACKER, box_center, box_diag,  # noqa: F401
                         find_lost, forget_old, get_person)
from sim3d.video_io import open_source, open_writer


def run(src, name, sr_name=None):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    pose, model = YOLO(POSE), load_model(WEIGHTS, device)
    cap = open_source(src)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    sr_name = resolve_sr(sr_name, int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)))
    sr = load_sr(sr_name, device) if sr_name else None
    print(f"[multi] 고해상도 변환: {sr_name or '끔'}")
    writer, path = open_writer(cap, name, fps)
    decide_at = max(round(ALARM_SEC * fps), round(POST_SEC * fps))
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
            p = get_person(people, pid, box, frame_no, fps, active, lambda: new_person(fps))
            p["box"] = box
            ids_seen.add(p["label"])
            started = update_person(p, xy, conf, model, fps, device, decide_at, frame_no)
            if started:
                counts[started] += 1
            if p["shown"][-1] is not None:
                draw_person(frame, box, xy, conf >= KPT_CONF, p["shown"][-1])
            draw_label(frame, box, p["label"], p)
        for ev in tick_missing(people, active, fps):
            counts[ev] += 1
        forget_old(people, frame_no, fps)
        event = worst_event(people)
        if event:
            draw_banner(frame, event)
        if sr:
            draw_sr_badge(frame, sr_name)
        writer.write(frame)
        frame_no += 1
    for p in people.values():
        for ev in flush_alarm(p["alarm"], p["probs"], fps):
            counts[ev] += 1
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
