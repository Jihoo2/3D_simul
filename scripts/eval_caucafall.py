import argparse
import csv
import re

import numpy as np
from ultralytics import YOLO

from sim3d import paths

DATA_ROOT = paths.DATASET_DIR / "caucafall" / "Dataset CAUCAFall" / "CAUCAFall"
OUT_DIR = paths.ROOT / "runs" / "eval"
FALL_CLASSES = {1, 2}
MIN_RUN = 5
CONF = 0.25


# ---------- 데이터 ----------
def videos():
    return sorted(p for p in DATA_ROOT.glob("Subject.*/*") if p.is_dir())


def frame_number(path):
    return int(re.sub(r"\D", "", path.stem) or 0)


def frames(folder):
    return sorted(folder.glob("*.png"), key=frame_number)


def gt_label(png):
    txt = png.with_suffix(".txt")
    text = txt.read_text().split() if txt.exists() else []
    return int(text[0]) if text else 0


# ---------- 예측 ----------
CHUNK = 32


def predict_chunks(model, files, **kwargs):
    files = [str(f) for f in files]
    for i in range(0, len(files), CHUNK):
        yield from model.predict(files[i:i + CHUNK], verbose=False, **kwargs)


def frame_prediction(result):
    if len(result.boxes) == 0:
        return -1
    best = int(result.boxes.conf.argmax())
    return int(int(result.boxes.cls[best]) in FALL_CLASSES)


def predict(model, imgs, imgsz):
    return np.array([frame_prediction(r) for r in predict_chunks(model, imgs, imgsz=imgsz, conf=CONF)])


# ---------- 사건 판정 ----------
def run_start(flags, n):
    count = 0
    for i, f in enumerate(flags):
        count = count + 1 if f else 0
        if count == n:
            return i - n + 1
    return None


def video_row(folder, gt, pred):
    is_fall = folder.name.startswith("Fall")
    alarm = run_start(pred == 1, MIN_RUN)
    onset = int(np.argmax(gt == 1)) if is_fall else None
    delay = alarm - onset if is_fall and alarm is not None else None
    return {"subject": folder.parent.name, "activity": folder.name, "is_fall": is_fall, "frames": len(gt),
            "alarm": alarm is not None, "delay": delay, "person_found": float(np.mean(pred >= 0)),
            "tp": int(np.sum((pred == 1) & (gt == 1))), "fp": int(np.sum((pred == 1) & (gt == 0))),
            "fn": int(np.sum((pred != 1) & (gt == 1))), "tn": int(np.sum((pred != 1) & (gt == 0)))}


# ---------- 요약 ----------
def frame_scores(rows):
    tp, fp, fn, tn = (sum(r[k] for r in rows) for k in ("tp", "fp", "fn", "tn"))
    precision, recall = tp / max(tp + fp, 1), tp / max(tp + fn, 1)
    return precision, recall, 2 * precision * recall / max(precision + recall, 1e-9), (tp + tn) / max(tp + fp + fn + tn, 1)


def summarize(rows):
    falls, adls = [r for r in rows if r["is_fall"]], [r for r in rows if not r["is_fall"]]
    p, r, f1, acc = frame_scores(rows)
    delays = [x["delay"] for x in falls if x["delay"] is not None]
    print(f"[eval] 프레임: 정밀도 {p:.3f}, 재현율 {r:.3f}, F1 {f1:.3f}, 정확도 {acc:.3f}")
    print(f"[eval] 낙상 검출 {sum(x['alarm'] for x in falls)}/{len(falls)}, "
          f"일상 오경보 {sum(x['alarm'] for x in adls)}/{len(adls)}")
    print(f"[eval] 경보 지연 중앙값 {np.median(delays) if delays else float('nan'):.0f}프레임, "
          f"사람 검출률 {np.mean([x['person_found'] for x in rows]):.3f}")
    for activity in sorted({x["activity"] for x in rows}):
        group = [x for x in rows if x["activity"] == activity]
        print(f"[eval]   {activity:16s} 경보 {sum(x['alarm'] for x in group)}/{len(group)}")


def save_rows(rows, name):
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    path = OUT_DIR / f"caucafall_{name}.csv"
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"[eval] → {path}")


def main(args):
    model = YOLO(args.weights)
    rows = []
    for folder in videos():
        imgs = frames(folder)
        rows.append(video_row(folder, np.array([gt_label(p) for p in imgs]), predict(model, imgs, args.imgsz)))
        print(f"[eval] {folder.parent.name}/{folder.name}: {len(imgs)}프레임")
    summarize(rows)
    save_rows(rows, args.name)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--weights", default=str(paths.ROOT / "runs" / "pose" / "exp1_synth" / "weights" / "best.pt"))
    parser.add_argument("--name", default="exp1_synth")
    parser.add_argument("--imgsz", type=int, default=960)
    main(parser.parse_args())
