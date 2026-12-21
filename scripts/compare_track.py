"""같은 영상에서 predict(한 명)와 track(ID별) 경로의 관절·판단을 프레임마다 비교한다."""
import sys
from collections import deque

import cv2
import numpy as np
import torch
from ultralytics import YOLO

import demo_multi as dm
import demo_video as dv
from sim3d.fall_model import load_model
from sim3d.kpt_seq import frames_needed


def main(src):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    pose_p, pose_t, model = YOLO(dv.POSE), YOLO(dv.POSE), load_model(dv.WEIGHTS, device)
    cap = cv2.VideoCapture(src)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    buf = deque(maxlen=frames_needed(fps))
    people, a, b, diffs, frame_no = {}, [], [], [], 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        person = dv.best_person(pose_p.predict(frame, imgsz=960, conf=0.25, verbose=False)[0])
        tracked = dm.tracked_people(pose_t.track(frame, imgsz=960, conf=0.25, persist=True, tracker=dm.TRACKER, verbose=False)[0])
        if person is not None and tracked:
            _, xy_p, conf_p = person
            pid, _, xy_t, conf_t = tracked[0]
            buf.append((xy_p, conf_p >= dv.KPT_CONF))
            a.append(int(dv.class_probs(model, buf, fps, device).argmax()))
            p = people.setdefault(pid, dm.new_person(fps))
            dm.update_person(p, xy_t, conf_t, model, fps, device, 10 ** 9, frame_no)
            b.append(int(p["probs"][-1].argmax()))
            diffs.append(float(np.abs(xy_p - xy_t).mean()))
            if len(diffs) <= 3:
                print(f"[cmp] 프레임 {frame_no}: predict 판단 {a[-1]}, track 판단 {b[-1]}, 관절 차이 {diffs[-1]:.2f}px, "
                      f"track 버퍼 길이 {len(p['buffer'])}/{p['buffer'].maxlen}, 사람 수 {len(tracked)}")
        frame_no += 1
    print(f"[cmp] 비교 프레임 {len(a)}, 관절 평균 차이 {np.mean(diffs):.2f}px")
    print(f"[cmp] predict 판단 비율 {np.round(np.bincount(a, minlength=4) / len(a), 2)}")
    print(f"[cmp] track   판단 비율 {np.round(np.bincount(b, minlength=4) / len(b), 2)}")


if __name__ == "__main__":
    main(sys.argv[1])
