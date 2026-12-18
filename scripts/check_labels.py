import json
import sys

import cv2
import numpy as np

from sim3d import paths

STATE_NAMES = ("normal", "falling", "fallen")
STATE_COLORS = ((80, 200, 80), (0, 165, 255), (60, 60, 230))
SKELETON = [(0, 1), (0, 2), (1, 3), (2, 4), (5, 6), (5, 7), (7, 9), (6, 8), (8, 10),
            (5, 11), (6, 12), (11, 12), (11, 13), (13, 15), (12, 14), (14, 16)]
TILE = (480, 270)
CROP = 300
CROP_MARGIN = 1.3
COLS = 4


def synth_dir(clip_id):
    return paths.clip_dir(clip_id) / "synth"


def draw_skeleton(img, kpts):
    for a, b in SKELETON:
        if kpts[a][2] and kpts[b][2]:
            cv2.line(img, tuple(map(int, kpts[a][:2])), tuple(map(int, kpts[b][:2])), (255, 255, 0), 1)
    for i, (x, y, v) in enumerate(kpts):
        if v:
            cv2.circle(img, (int(x), int(y)), 3, (0, 0, 255) if i < 5 else (255, 0, 255), -1 if v == 2 else 1)


def draw_label(img, label):
    color = STATE_COLORS[label["state"]]
    x1, y1, x2, y2 = map(int, label["bbox"])
    cv2.rectangle(img, (x1, y1), (x2, y2), color, 1)
    draw_skeleton(img, label["keypoints"])
    return img


def caption(img, label):
    text = f"{label['frame']} {STATE_NAMES[label['state']]}"
    cv2.putText(img, text, (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.7, STATE_COLORS[label["state"]], 2)
    return img


def crop_box(img, bbox):
    x1, y1, x2, y2 = bbox
    half = max(x2 - x1, y2 - y1) * CROP_MARGIN / 2
    cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
    pad = int(half) + 1
    big = cv2.copyMakeBorder(img, pad, pad, pad, pad, cv2.BORDER_CONSTANT)
    a, b = int(cy - half) + pad, int(cx - half) + pad
    return cv2.resize(big[a:a + 2 * int(half), b:b + 2 * int(half)], (CROP, CROP),
                      interpolation=cv2.INTER_CUBIC)


def grid(tiles):
    rows = -(-len(tiles) // COLS)
    tiles = tiles + [np.zeros_like(tiles[0])] * (rows * COLS - len(tiles))
    return np.vstack([np.hstack(tiles[r * COLS:(r + 1) * COLS]) for r in range(rows)])


def load_image(folder, label):
    return draw_label(cv2.imread(str(folder / "images" / label["image"])), label)


def pick_labels(labels, n=12):
    return [labels[i] for i in np.unique(np.linspace(0, len(labels) - 1, n).astype(int))]


def main(clip_id, sub=""):
    folder = synth_dir(clip_id) / sub
    data = json.loads((folder / "labels.json").read_text())
    images = [(load_image(folder, l), l) for l in pick_labels(data["labels"])]
    full = [caption(cv2.resize(img, TILE), l) for img, l in images]
    crops = [caption(crop_box(img, l["bbox"]), l) for img, l in images]
    cv2.imwrite(str(folder / "check_grid.jpg"), grid(full))
    cv2.imwrite(str(folder / "check_crops.jpg"), grid(crops))
    print(f"[check] 상태별 프레임 수 {data['meta']['state_counts']} → check_grid.jpg, check_crops.jpg")


if __name__ == "__main__":
    main(*(sys.argv[1:3] if len(sys.argv) > 1 else ["gmd_s3_fall_05"]))
