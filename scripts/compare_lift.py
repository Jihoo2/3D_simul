"""같은 영상·같은 프레임을 여러 변환기로 3D로 바꿔 정면(x-y)·측면(z-y)으로 나란히 그린다 (진단 전용).
앱과 같게: YOLO 추적 + 저해상도면 자동 고해상도 변환, 9프레임 창.
사용: PYTHONPATH=src python scripts/compare_lift.py 영상 [변환기 이름 ...]"""
import sys
from collections import deque
from pathlib import Path

import cv2
import matplotlib
import numpy as np
import torch

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from ultralytics import YOLO  # noqa: E402

from sim3d import paths  # noqa: E402
from sim3d.enhance import load_sr, resolve_sr, upscale  # noqa: E402
from sim3d.lift import T_LIFT, lift_person, load_lifter  # noqa: E402
from sim3d.pose import KPT_CONF, POSE, tracked_people  # noqa: E402
from sim3d.track import TRACKER  # noqa: E402

SK = [[0, 1], [0, 2], [1, 3], [2, 4], [5, 6], [5, 7], [7, 9], [6, 8], [8, 10],
      [5, 11], [6, 12], [11, 12], [11, 13], [13, 15], [12, 14], [14, 16]]
LEFT = {1, 3, 5, 7, 9, 11, 13, 15}
N_SHOW = 6
OUT = paths.ROOT / "runs" / "diag" / "compare_lift.png"


def track_video(path, device):
    """프레임마다 (원본 프레임, 9프레임 창 버퍼 사본) — 사람이 잡힌 프레임만."""
    cap, pose, buf, out = cv2.VideoCapture(str(path)), YOLO(POSE), deque(maxlen=T_LIFT), []
    sr = None
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if sr is None:
            name = resolve_sr("auto", frame.shape[0])
            sr = load_sr(name, device) if name else False
        big = upscale(sr, frame) if sr else frame
        found = tracked_people(pose.track(big, imgsz=960, conf=0.25, persist=True, tracker=TRACKER, verbose=False)[0])
        if found:
            _, box, xy, conf = found[0]
            k = frame.shape[1] / big.shape[1]
            buf.append((xy * k, conf >= KPT_CONF))
            if len(buf) == T_LIFT:
                out.append((frame, list(buf), box * k))
    return out


def draw(ax, j, a, b, title):
    for p, q in SK:
        ax.plot(j[[p, q], a], j[[p, q], b], "r" if (p in LEFT and q in LEFT) else "b")
    ax.set_aspect("equal")
    ax.set_title(title, fontsize=8)
    ax.tick_params(labelsize=6)


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    video, names = Path(sys.argv[1]), sys.argv[2:] or ["lift_v1", "lift_cmu", "lift_occ"]
    models = {n: load_lifter(paths.ROOT / "runs" / "lift" / n / "best.pt", device) for n in names}
    items = track_video(video, device)
    picks = np.linspace(len(items) // 2, len(items) - 1, N_SHOW).astype(int)   # 뒷부분(넘어짐·누움) 위주
    fig, ax = plt.subplots(N_SHOW, 1 + 2 * len(names), figsize=(2.3 * (1 + 2 * len(names)), 2.3 * N_SHOW))
    for r, i in enumerate(picks):
        frame, buf, box = items[i]
        x1, y1, x2, y2 = box.astype(int)
        ax[r, 0].imshow(cv2.cvtColor(frame[max(y1 - 10, 0):y2 + 10, max(x1 - 10, 0):x2 + 10], cv2.COLOR_BGR2RGB))
        ax[r, 0].set_title(f"#{i}", fontsize=8)
        ax[r, 0].axis("off")
        for c, (n, m) in enumerate(models.items()):
            joints, hip = lift_person(m, buf, device)
            draw(ax[r, 1 + 2 * c], joints, 0, 1, f"{n} front")
            draw(ax[r, 2 + 2 * c], joints, 2, 1, f"{n} side hip {hip:.2f}")
    plt.tight_layout()
    plt.savefig(OUT, dpi=80)
    print("저장:", OUT)


if __name__ == "__main__":
    main()
