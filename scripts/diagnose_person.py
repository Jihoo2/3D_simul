"""사람별 프레임 판단을 출력한다: 경보가 왜 안 났는지 확인용 (진단 전용).
사용: python scripts/diagnose_person.py 영상 시작프레임 끝프레임 [변환모델 예: x4v3]"""
import sys

import cv2
import torch
from ultralytics import YOLO

import demo_multi as dm
import demo_video as dv
from sim3d.enhance import load_sr, upscale
from sim3d.fall_model import load_model


def frame_line(f, pid, conf, p):
    vis = int((conf >= dv.KPT_CONF).sum())
    if p["shown"][-1] is None:
        return f"{f:4d} ID{pid} 보임{vis:2d}  판단보류  run={p['run']:3d} event={p['event']}"
    pr = " ".join(f"{x:.2f}" for x in p["probs"][-1])
    return f"{f:4d} ID{pid} 보임{vis:2d}  [{pr}]  run={p['run']:3d} event={p['event']}"


def run(src, start, end, sr_name=None):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    pose, model = YOLO(dv.POSE), load_model(dv.WEIGHTS, device)
    sr = load_sr(sr_name, device) if sr_name else None
    cap = dv.open_source(src)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    decide_at = max(round(dv.ALARM_SEC * fps), round(dv.POST_SEC * fps))
    print(f"fps={fps:.1f} 경보까지={round(dv.ALARM_SEC * fps)}프레임 확률순서=[normal falling fallen floor]")
    people, f = {}, 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        big = upscale(sr, frame) if sr else frame
        r = pose.track(big, imgsz=960, conf=0.25, persist=True, tracker=dm.TRACKER, verbose=False)[0]
        k = frame.shape[1] / big.shape[1]
        found = [(pid, box * k, xy * k, conf) for pid, box, xy, conf in dm.tracked_people(r)]
        for pid, box, xy, conf in found:
            p = people.setdefault(pid, dm.new_person(fps))
            dm.update_person(p, xy, conf, model, fps, device, decide_at, f)
            if start <= f <= end:
                print(frame_line(f, pid, conf, p))
        if start <= f <= end and not found:
            print(f"{f:4d} 사람 없음")
        dm.forget_old(people, f, fps)
        f += 1


if __name__ == "__main__":
    run(sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), sys.argv[4] if len(sys.argv) > 4 else None)
