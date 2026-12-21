import cv2
import numpy as np
import torch

import eval_caucafall as base
import eval_caucafall_seq as seq
from sim3d import paths
from sim3d.fall_model import CLASSES

WEIGHTS = paths.ROOT / "runs" / "seq" / "exp2_kptseq" / "best.pt"
OUT = paths.ROOT / "runs" / "eval" / "alarms"
COLORS = [(80, 200, 80), (0, 165, 255), (60, 60, 230)]
SKELETON = [(0, 1), (0, 2), (1, 3), (2, 4), (5, 6), (5, 7), (7, 9), (6, 8), (8, 10),
            (5, 11), (6, 12), (11, 12), (11, 13), (13, 15), (12, 14), (14, 16)]
TILE = (360, 240)


def video_info(model, folder, device):
    d = np.load(seq.cache_path(folder))
    mask = d["conf"] >= seq.KPT_CONF
    cls = seq.classify(model, seq.windows(d["xy"], mask, seq.video_fps(folder)), device)
    cls = np.where(d["conf"].sum(1) > 0, cls, 0)
    return d["xy"], mask, cls


def longest_run(flags):
    best = count = 0
    for f in flags:
        count = count + 1 if f else 0
        best = max(best, count)
    return best


def pick_frames(n, alarm, gt):
    if alarm is not None:
        idx = np.linspace(alarm - 10, alarm + 25, 8)
    else:
        on = np.flatnonzero(gt == 1)
        idx = np.linspace(on[0], on[-1], 8) if len(on) else np.linspace(0, n - 1, 8)
    return np.clip(idx.astype(int), 0, n - 1)


def draw(img, xy, mask, cls, frame):
    for a, b in SKELETON:
        if mask[a] and mask[b]:
            cv2.line(img, tuple(xy[a].astype(int)), tuple(xy[b].astype(int)), (255, 255, 0), 2)
    for (x, y), m in zip(xy, mask):
        if m:
            cv2.circle(img, (int(x), int(y)), 3, (255, 0, 255), -1)
    cv2.putText(img, f"{frame} {CLASSES[cls]}", (8, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.9, COLORS[cls], 2)
    return cv2.resize(img, TILE)


def save_sheet(folder, imgs, xy, mask, cls, frames, name):
    tiles = [draw(cv2.imread(str(imgs[f])), xy[f], mask[f], cls[f], f) for f in frames]
    sheet = np.vstack([np.hstack(tiles[:4]), np.hstack(tiles[4:])])
    OUT.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(OUT / f"{name}.jpg"), sheet)


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = seq.load_model(WEIGHTS, device)
    for folder in base.videos():
        imgs = base.frames(folder)
        gt = np.array([base.gt_label(p) for p in imgs])
        xy, mask, cls = video_info(model, folder, device)
        alarm = base.run_start(cls == 2, seq.alarm_frames(seq.video_fps(folder)))
        is_fall = folder.name.startswith("Fall")
        if is_fall == (alarm is not None):
            continue
        kind = "미검출" if is_fall else "오경보"
        name = f"{kind}_{folder.parent.name}_{folder.name.replace(' ', '_')}"
        save_sheet(folder, imgs, xy, mask, cls, pick_frames(len(imgs), alarm, gt), name)
        print(f"[inspect] {kind} {folder.parent.name}/{folder.name}: 프레임 {len(imgs)}, 경보 {alarm}, "
              f"fallen 비율 {np.mean(cls == 2):.2f}, 최장 fallen 연속 {longest_run(cls == 2)}")
    print(f"[inspect] → {OUT}")


if __name__ == "__main__":
    main()
