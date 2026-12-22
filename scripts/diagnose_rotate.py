"""회전 검출 진단: 최근 2초 안에 보였던 사람을 놓친 프레임에서만 영상을 돌려 다시 찾으면 몇 프레임이 살아나는지 센다.
앱·판단은 건드리지 않는다. 사용: python scripts/diagnose_rotate.py 영상1 [영상2 ...]"""
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from ultralytics import YOLO  # noqa: E402
from sim3d.pose import POSE, KPT_CONF  # noqa: E402
from sim3d.enhance import resolve_sr, load_sr, upscale  # noqa: E402

ROTATIONS = {"180": cv2.ROTATE_180, "90cw": cv2.ROTATE_90_CLOCKWISE, "90ccw": cv2.ROTATE_90_COUNTERCLOCKWISE}
MIN_KPTS = 5        # 보이는 관절이 이 이상인 사람이 있으면 "찾음"
LOST_SEC = 2.0      # 이 시간 안에 보였던 사람만 다시 찾는다
SAVE_PER_ANGLE = 3  # 각도별로 저장할 회복 예시 수
OUT = Path("runs/diag/rotate")


def found(model, img):
    """앱과 같은 설정으로 검출하고, 관절이 충분히 보이는 사람이 있는지 돌려준다."""
    r = model.predict(img, imgsz=960, conf=0.25, verbose=False)[0]
    if r.keypoints is None or r.keypoints.conf is None:
        return False, r
    n = (r.keypoints.conf.cpu().numpy() >= KPT_CONF).sum(1)
    return bool((n >= MIN_KPTS).any()), r


def save(r, name):
    OUT.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(OUT / name), r.plot())


def try_rotations(model, big, stats, stem, i):
    """돌린 영상 3가지로 다시 검출. 하나라도 찾으면 True."""
    hit = False
    for name, code in ROTATIONS.items():
        ok, r = found(model, cv2.rotate(big, code))
        if ok:
            stats[name] += 1
            hit = True
            if stats[name] <= SAVE_PER_ANGLE:
                save(r, f"{stem}_{i:05d}_{name}.jpg")
    return hit


def diagnose(model, sr, path):
    cap = cv2.VideoCapture(str(path))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    stats = {"frames": 0, "seen": 0, "lost": 0, "any": 0, **{k: 0 for k in ROTATIONS}}
    cost, last_seen, i = [], None, 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        big = upscale(sr, frame) if sr else frame
        stats["frames"] += 1
        if found(model, big)[0]:
            stats["seen"] += 1
            last_seen = i
        elif last_seen is not None and (i - last_seen) / fps <= LOST_SEC:
            stats["lost"] += 1
            t0 = time.perf_counter()
            if try_rotations(model, big, stats, path.stem, i):
                stats["any"] += 1
                last_seen = i
            cost.append((time.perf_counter() - t0) * 1000)
        i += 1
    return stats, (np.mean(cost) if cost else 0.0)


def report(path, s, ms):
    print(f"[rot] {path.name}: 프레임 {s['frames']} | 검출 {s['seen']} | 놓침(2초 안) {s['lost']} | "
          f"회복 {s['any']} (180 {s['180']}, 90cw {s['90cw']}, 90ccw {s['90ccw']}) | 추가 {ms:.0f}ms/놓친 프레임")


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, srs = YOLO(POSE), {}
    for path in map(Path, sys.argv[1:]):
        h = int(cv2.VideoCapture(str(path)).get(cv2.CAP_PROP_FRAME_HEIGHT))
        name = resolve_sr("auto", h)
        if name and name not in srs:
            srs[name] = load_sr(name, device)
        s, ms = diagnose(model, srs.get(name), path)
        report(path, s, ms)


if __name__ == "__main__":
    main()
