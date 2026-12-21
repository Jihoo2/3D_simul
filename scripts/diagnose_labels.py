"""합성 라벨의 관절 정의가 COCO와 다른지 확인 (진단 전용).
기존 COCO 모델의 예측과 라벨의 차이를 관절별로 재서, 합성과 COCO를 나란히 비교한다.
사용: python scripts/diagnose_labels.py"""
import random

import numpy as np
from ultralytics import YOLO

from sim3d import paths

NAMES = ["코", "왼눈", "오른눈", "왼귀", "오른귀", "왼어깨", "오른어깨", "왼팔꿈치", "오른팔꿈치",
         "왼손목", "오른손목", "왼엉덩이", "오른엉덩이", "왼무릎", "오른무릎", "왼발목", "오른발목"]
N_IMAGES = 400
CONF = 0.5


def read_label(path):
    rows = [list(map(float, ln.split())) for ln in path.read_text().splitlines() if ln.strip()]
    return [(np.array(r[1:5]), np.array(r[5:]).reshape(17, 3)) for r in rows]


def match(boxes, box):
    d = np.abs(boxes[:, :2] - box[:2]).sum(1)
    return int(d.argmin()) if len(boxes) else None


def offsets(model, imgs, label_of):
    out = []
    for r in model.predict([str(p) for p in imgs], imgsz=640, conf=0.25, verbose=False, stream=True):
        if len(r.boxes) == 0:
            continue
        boxes = r.boxes.xywhn.cpu().numpy()
        kp, kc = r.keypoints.xyn.cpu().numpy(), r.keypoints.conf.cpu().numpy()
        for box, gt in read_label(label_of(r.path)):
            i = match(boxes, box)
            ok = (gt[:, 2] > 0) & (kc[i] >= CONF)
            d = (kp[i] - gt[:, :2]) / max(box[3], 1e-6)
            d[~ok] = np.nan
            out.append(d)
    return np.array(out)


def report(title, d):
    dist = np.sqrt((d ** 2).sum(2))
    print(f"[lab] {title} (사람 {len(d)}명) — 관절별 평균 거리 / 평균 x·y 치우침 (사람 키 대비 %)")
    for j, name in enumerate(NAMES):
        print(f"[lab]   {name:6s} 거리 {np.nanmean(dist[:, j]) * 100:5.1f}%   "
              f"x {np.nanmean(d[:, j, 0]) * 100:+5.1f}%  y {np.nanmean(d[:, j, 1]) * 100:+5.1f}%")


def main():
    rng = random.Random(0)
    model = YOLO("yolo11s-pose.pt")
    synth = sorted((paths.DATASET_DIR / "synth_fall" / "images" / "val").glob("*.png"))
    coco = sorted((paths.DATASET_DIR / "coco-pose" / "images" / "val2017").glob("*.jpg"))
    lab = lambda p, root, split: paths.DATASET_DIR / root / "labels" / split / (p.rsplit("/", 1)[1].rsplit(".", 1)[0] + ".txt")
    report("COCO val (기준선)", offsets(model, rng.sample(coco, N_IMAGES), lambda p: lab(p, "coco-pose", "val2017")))
    report("합성 val", offsets(model, rng.sample(synth, N_IMAGES), lambda p: lab(p, "synth_fall", "val")))


if __name__ == "__main__":
    main()
