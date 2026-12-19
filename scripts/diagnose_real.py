import cv2
import numpy as np
from ultralytics import YOLO

from sim3d import paths

REAL_ROOT = paths.DATASET_DIR / "caucafall" / "Dataset CAUCAFall" / "CAUCAFall"
SYNTH_LABELS = paths.DATASET_DIR / "synth_fall" / "labels" / "train"
OUT = paths.ROOT / "runs" / "eval" / "diagnose_real.jpg"
MODELS = {"coco_pretrained": "yolo11s-pose.pt",
          "exp1_synth": str(paths.ROOT / "runs" / "pose" / "exp1_synth" / "weights" / "best.pt")}
STEP = 10
THRESHOLDS = (0.25, 0.10)


CHUNK = 32


def predict_chunks(model, files, **kwargs):
    files = [str(f) for f in files]
    for i in range(0, len(files), CHUNK):
        yield from model.predict(files[i:i + CHUNK], verbose=False, **kwargs)


def sample_frames():
    return sorted(REAL_ROOT.glob("Subject.*/*/*.png"))[::STEP]


def top_conf(result):
    return float(result.boxes.conf.max()) if len(result.boxes) else 0.0


def detection_rates(model, frames):
    confs = np.array([top_conf(r) for r in predict_chunks(model, frames, imgsz=960, conf=0.05)])
    return {t: float(np.mean(confs >= t)) for t in THRESHOLDS}, float(np.median(confs))


def height_ratios(txts):
    return np.array([float(t.read_text().split()[4]) for t in txts if t.read_text().split()])


def real_heights(frames):
    return height_ratios([f.with_suffix(".txt") for f in frames if f.with_suffix(".txt").exists()])


def synth_heights():
    return height_ratios(sorted(SYNTH_LABELS.glob("*.txt"))[::STEP])


def save_grid(model, frames, n=8):
    picks = [frames[i] for i in np.linspace(0, len(frames) - 1, n).astype(int)]
    tiles = [cv2.resize(r.plot(), (480, 360)) for r in model.predict([str(p) for p in picks], imgsz=960,
                                                                       conf=0.10, verbose=False)]
    cv2.imwrite(str(OUT), np.vstack([np.hstack(tiles[:4]), np.hstack(tiles[4:])]))


def main():
    frames = sample_frames()
    h, w = cv2.imread(str(frames[0])).shape[:2]
    print(f"[diag] 실제 프레임 {len(frames)}장, 크기 {w}x{h}")
    real, synth = real_heights(frames), synth_heights()
    print(f"[diag] 사람 키 / 화면 높이: 실제 중앙값 {np.median(real):.2f}, 합성 중앙값 {np.median(synth):.2f}")
    for name, weights in MODELS.items():
        rates, med = detection_rates(YOLO(weights), frames)
        print(f"[diag] {name:16s} 검출률 conf≥0.25: {rates[0.25]:.3f}, conf≥0.10: {rates[0.10]:.3f}, 최고 신뢰도 중앙값 {med:.2f}")
    OUT.parent.mkdir(parents=True, exist_ok=True)
    save_grid(YOLO(MODELS["exp1_synth"]), frames)
    print(f"[diag] → {OUT}")


if __name__ == "__main__":
    main()
