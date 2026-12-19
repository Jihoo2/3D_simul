import json
import shutil

import cv2
import numpy as np

from sim3d import paths

OUT_DIR = paths.DATASET_DIR / "synth_fall"
VAL_RATIO = 0.15
SEED = 0
MIN_BOX = 8
NAMES = ["normal", "falling", "fallen"]
FLIP_IDX = [0, 2, 1, 4, 3, 6, 5, 8, 7, 10, 9, 12, 11, 14, 13, 16, 15]
SKELETON = [(5, 7), (7, 9), (6, 8), (8, 10), (5, 6), (5, 11), (6, 12), (11, 12),
            (11, 13), (13, 15), (12, 14), (14, 16)]
COLORS = [(80, 200, 80), (0, 165, 255), (60, 60, 230)]


# ---------- 모으기·나누기 ----------
def view_dirs():
    return sorted(p.parent for p in paths.OUTPUT_DIR.glob("*/synth/view_*/labels.json"))


def clip_of(view_dir):
    return view_dir.parents[1].name


def split_clips(clips):
    rng = np.random.default_rng(SEED)
    val = set()
    for kind in ("fall", "adl"):
        group = sorted(c for c in clips if kind in c)
        rng.shuffle(group)
        val.update(group[:max(1, round(len(group) * VAL_RATIO))])
    return val


# ---------- 라벨 변환 ----------
def box_line(bbox, w, h):
    x1, y1, x2, y2 = bbox
    return [(x1 + x2) / 2 / w, (y1 + y2) / 2 / h, (x2 - x1) / w, (y2 - y1) / h]


def kpt_values(kpts, w, h):
    out = []
    for x, y, v in kpts:
        out += [x / w, y / h, v] if v else [0.0, 0.0, 0]
    return out


def yolo_line(label, w, h):
    values = box_line(label["bbox"], w, h) + kpt_values(label["keypoints"], w, h)
    return " ".join([str(label["state"])] + [f"{v:.6f}" if isinstance(v, float) else str(v) for v in values])


def too_small(bbox):
    return bbox[2] - bbox[0] < MIN_BOX or bbox[3] - bbox[1] < MIN_BOX


# ---------- 쓰기 ----------
def reset_dirs():
    if OUT_DIR.exists():
        shutil.rmtree(OUT_DIR)
    for split in ("train", "val"):
        (OUT_DIR / "images" / split).mkdir(parents=True)
        (OUT_DIR / "labels" / split).mkdir(parents=True)


def write_view(view_dir, split, counts):
    data = json.loads((view_dir / "labels.json").read_text())
    w, h = data["meta"]["size"]
    stem = f"{clip_of(view_dir)}_{view_dir.name}"
    for label in data["labels"]:
        if too_small(label["bbox"]):
            continue
        name = f"{stem}_{label['frame']:05d}"
        (OUT_DIR / "images" / split / f"{name}.png").symlink_to((view_dir / "images" / label["image"]).resolve())
        (OUT_DIR / "labels" / split / f"{name}.txt").write_text(yolo_line(label, w, h) + "\n")
        counts[split][label["state"]] += 1


def write_yaml():
    names = "\n".join(f"  {i}: {n}" for i, n in enumerate(NAMES))
    (OUT_DIR / "data.yaml").write_text(
        f"path: {OUT_DIR}\ntrain: images/train\nval: images/val\n"
        f"kpt_shape: [17, 3]\nflip_idx: {FLIP_IDX}\nnames:\n{names}\n")


# ---------- 역변환 확인 ----------
def read_label(txt, w, h):
    v = np.array(txt.read_text().split(), dtype=float)
    cx, cy, bw, bh = v[1:5] * [w, h, w, h]
    kpts = v[5:].reshape(17, 3) * [w, h, 1]
    return int(v[0]), (cx - bw / 2, cy - bh / 2, cx + bw / 2, cy + bh / 2), kpts


def draw_back(img_path):
    img = cv2.imread(str(img_path))
    h, w = img.shape[:2]
    cls, (x1, y1, x2, y2), kpts = read_label(OUT_DIR / "labels" / "train" / f"{img_path.stem}.txt", w, h)
    cv2.rectangle(img, (int(x1), int(y1)), (int(x2), int(y2)), COLORS[cls], 2)
    for a, b in SKELETON:
        if kpts[a, 2] and kpts[b, 2]:
            cv2.line(img, tuple(kpts[a, :2].astype(int)), tuple(kpts[b, :2].astype(int)), (255, 255, 0), 1)
    cv2.putText(img, NAMES[cls], (int(x1), max(int(y1) - 6, 16)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, COLORS[cls], 2)
    return cv2.resize(img, (480, 270))


def save_check(n=8):
    imgs = sorted((OUT_DIR / "images" / "train").glob("*.png"))
    picks = [imgs[i] for i in np.random.default_rng(SEED).choice(len(imgs), min(n, len(imgs)), replace=False)]
    tiles = [draw_back(p) for p in picks]
    tiles += [np.zeros_like(tiles[0])] * (-len(tiles) % 4)
    grid = np.vstack([np.hstack(tiles[i:i + 4]) for i in range(0, len(tiles), 4)])
    cv2.imwrite(str(OUT_DIR / "check_yolo.jpg"), grid)


def main():
    views = view_dirs()
    val = split_clips({clip_of(v) for v in views})
    reset_dirs()
    counts = {"train": [0, 0, 0], "val": [0, 0, 0]}
    for view_dir in views:
        write_view(view_dir, "val" if clip_of(view_dir) in val else "train", counts)
    write_yaml()
    save_check()
    print(f"[yolo] 시점 {len(views)}개, 검증 클립 {len(val)}개: {sorted(val)}")
    for split, c in counts.items():
        print(f"[yolo] {split}: {sum(c)}장 (normal {c[0]}, falling {c[1]}, fallen {c[2]})")
    print(f"[yolo] → {OUT_DIR}/data.yaml")


if __name__ == "__main__":
    main()
