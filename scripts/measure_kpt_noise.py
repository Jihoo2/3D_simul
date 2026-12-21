"""저해상도 관절 노이즈 실측: GMDCSA 학습 영상을 원본/열화본으로 검출기에 넣어 같은 프레임의 관절 차이를 모은다.
분류기 검증 클립은 제외(split_clips). 결과: runs/seq/kpt_noise.npz → train_seq.py 증강에서 사용.
사용: POSE=검출기.pt python scripts/measure_kpt_noise.py"""
import random

import cv2
import numpy as np
from ultralytics import YOLO

import demo_video as dv
from sim3d import paths
from sim3d.kpt_seq import TARGET_FPS
from train_seq import split_clips

ROOT = paths.DATASET_DIR / "gmdcsa24"
OUT = paths.ROOT / "runs" / "seq" / "kpt_noise.npz"
DEGRADE_H = (200, 300)
JPEG_Q = (40, 80)
SEED = 0
CHUNK = 32


def clip_name(path):
    return f"gmd_s{path.parent.parent.name.split()[-1]}_{path.parent.name.lower()}_{path.stem}"


def train_videos():
    vids = sorted(ROOT.rglob("*.mp4"))
    names = sorted(p.parent.name for p in paths.OUTPUT_DIR.glob("gmd_*/kpts3d.npz"))
    val = split_clips(names)
    return [v for v in vids if clip_name(v) in names and clip_name(v) not in val]


def read_frames(path):
    cap, out, i = cv2.VideoCapture(str(path)), [], 0
    step = max(1, round((cap.get(cv2.CAP_PROP_FPS) or TARGET_FPS) / TARGET_FPS))
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if i % step == 0:
            out.append(frame)
        i += 1
    cap.release()
    return out


def degrade(img, small_h, quality):
    h, w = img.shape[:2]
    small = cv2.resize(img, (round(w * small_h / h), small_h), interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode(".jpg", small, [cv2.IMWRITE_JPEG_QUALITY, quality])
    return cv2.resize(cv2.imdecode(buf, cv2.IMREAD_COLOR), (w, h), interpolation=cv2.INTER_LINEAR)


def best(r):
    if len(r.boxes) == 0:
        return None
    i = int(r.boxes.conf.argmax())
    return r.boxes.xyxy[i].cpu().numpy(), r.keypoints.xy[i].cpu().numpy(), r.keypoints.conf[i].cpu().numpy()


def detect_all(model, imgs):
    out = []
    for i in range(0, len(imgs), CHUNK):
        out += [best(r) for r in model.predict(imgs[i:i + CHUNK], imgsz=960, conf=0.25, verbose=False)]
    return out


def measure(model, path, rng):
    frames = read_frames(path)
    small_h, quality = rng.randint(*DEGRADE_H), rng.randint(*JPEG_Q)
    refs = detect_all(model, frames)
    degs = detect_all(model, [degrade(f, small_h, quality) for f in frames])
    T = len(frames)
    err, drop = np.zeros((T, 17, 2), np.float32), np.zeros((T, 17), bool)
    miss, valid = np.zeros(T, bool), np.zeros(T, bool)
    for t, (ref, deg) in enumerate(zip(refs, degs)):
        if ref is None:
            continue
        valid[t] = True
        if deg is None:
            miss[t] = True
            continue
        height = max(float(ref[0][3] - ref[0][1]), 1.0)
        err[t] = (deg[1] - ref[1]) / height
        drop[t] = (ref[2] >= dv.KPT_CONF) & (deg[2] < dv.KPT_CONF)
    return err, drop, miss, valid


def summary(err, drop, miss, valid):
    ok = valid & ~miss
    dist = np.sqrt((err[ok] ** 2).sum(2))
    print(f"[noise] 유효 프레임 {valid.sum()}, 사람 놓침 {miss[valid].mean() * 100:.1f}%, "
          f"관절 누락 {drop[ok].mean() * 100:.1f}%, 관절 오차 중앙값 {np.median(dist) * 100:.1f}% "
          f"/ 90% {np.percentile(dist, 90) * 100:.1f}% (사람 키 대비)")


def main():
    rng = random.Random(SEED)
    model = YOLO(dv.POSE)
    vids = train_videos()
    print(f"[noise] 검출기 {dv.POSE}, 학습 클립 {len(vids)}개")
    parts = [measure(model, v, rng) for v in vids]
    starts = np.cumsum([0] + [len(p[0]) for p in parts])
    err, drop, miss, valid = (np.concatenate([p[k] for p in parts]) for k in range(4))
    np.savez(OUT, err=err, drop=drop, miss=miss, valid=valid, starts=starts)
    summary(err, drop, miss, valid)
    print(f"[noise] → {OUT}")


if __name__ == "__main__":
    main()
