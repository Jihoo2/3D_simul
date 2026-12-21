"""낯선 장면 진단: 같은 영상을 1단계(3클래스)·2단계(4클래스) 모델로 돌려 클래스 비율과 입력 품질 비교."""
import sys
from collections import deque

import cv2
import numpy as np
import torch
from ultralytics import YOLO

import demo_video as dv
from sim3d import paths
from sim3d.fall_model import load_model
from sim3d.kpt_seq import frames_needed

MODELS = {"1단계(3클래스)": ",".join(str(paths.ROOT / "runs" / "seq" / f"cmp_nobody_s{s}" / "best.pt") for s in (1, 2, 3)),
          "2단계(4클래스)": dv.WEIGHTS}


def main(src):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    pose = YOLO(dv.POSE)
    models = {k: load_model(w, device) for k, w in MODELS.items()}
    cap = cv2.VideoCapture(src)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    buffer, counts, heights, confs, missing = deque(maxlen=frames_needed(fps)), {k: [] for k in models}, [], [], 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        person = dv.best_person(pose.predict(frame, imgsz=960, conf=0.25, verbose=False)[0])
        if person is None:
            missing += 1
            continue
        box, xy, conf = person
        heights.append(box[3] - box[1])
        confs.append(conf.mean())
        buffer.append((xy, conf >= dv.KPT_CONF))
        for k, m in models.items():
            counts[k].append(int(dv.class_probs(m, buffer, fps, device).argmax()))
    h = frame.shape[0] if frame is not None else 0
    print(f"[domain] 사람 못 찾은 프레임 {missing}, 사람 키 중앙값 {np.median(heights):.0f}px (화면 높이 대비 {np.median(heights) / 240:.2f}), 관절 신뢰도 평균 {np.mean(confs):.2f}")
    for k, c in counts.items():
        b = np.bincount(c, minlength=4) / max(len(c), 1)
        print(f"[domain] {k}: normal {b[0]:.2f} / falling {b[1]:.2f} / fallen {b[2]:.2f} / floor {b[3]:.2f}")


if __name__ == "__main__":
    main(sys.argv[1])
