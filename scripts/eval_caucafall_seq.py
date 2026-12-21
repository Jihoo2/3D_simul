import argparse

import cv2
import numpy as np
import torch
from ultralytics import YOLO

import eval_caucafall as base
from sim3d import paths
from sim3d.fall_model import FallGRU
from sim3d.kpt_seq import TARGET_FPS, features, frames_needed, resample

CACHE = paths.ROOT / "runs" / "eval" / "cauca_kpts"
POSE = "yolo11s-pose.pt"
KPT_CONF = 0.3
ALARM_CLASSES = [2]   # fallen만 경보에 사용 (falling은 일상 동작에서도 자주 나옴)
ALARM_SEC = 0.75   # fallen이 0.75초 이어지면 경보 (CAUCAFall 20fps에서 15프레임)


# ---------- 1단계: COCO YOLO-Pose로 관절 (캐시) ----------
def cache_path(folder):
    return CACHE / f"{folder.parent.name}_{folder.name.replace(' ', '_')}.npz"


def best_person(result):
    if len(result.boxes) == 0:
        return np.zeros((17, 2)), np.zeros(17)
    i = int(result.boxes.conf.argmax())
    return result.keypoints.xy[i].cpu().numpy(), result.keypoints.conf[i].cpu().numpy()


def extract(pose, folder, imgs):
    path = cache_path(folder)
    if path.exists():
        d = np.load(path)
        return d["xy"], d["conf"]
    pairs = [best_person(r) for r in base.predict_chunks(pose, imgs, imgsz=960, conf=0.25)]
    xy, conf = np.array([p[0] for p in pairs]), np.array([p[1] for p in pairs])
    CACHE.mkdir(parents=True, exist_ok=True)
    np.savez(path, xy=xy, conf=conf)
    return xy, conf


# ---------- 2단계: 관절 시퀀스 → 상태 ----------
def alarm_frames(fps):
    return max(1, round(ALARM_SEC * fps))


def video_fps(folder):
    avi = next(folder.glob("*.avi"), None)
    fps = cv2.VideoCapture(str(avi)).get(cv2.CAP_PROP_FPS) if avi else 0
    return fps or TARGET_FPS


def windows(xy, mask, fps=TARGET_FPS):
    n = frames_needed(fps)
    pxy = np.concatenate([np.repeat(xy[:1], n - 1, 0), xy])
    pmask = np.concatenate([np.repeat(mask[:1], n - 1, 0), mask])
    return np.stack([features(*resample(pxy[t:t + n], pmask[t:t + n], fps)) for t in range(len(xy))])


def classify(model, feats, device):
    with torch.no_grad():
        return model(torch.from_numpy(feats).to(device)).argmax(1).cpu().numpy()


def load_model(weights, device):
    model = FallGRU().to(device)
    model.load_state_dict(torch.load(weights, map_location=device)["state"])
    return model.eval()


def main(args):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    pose, model, rows = YOLO(POSE), load_model(args.weights, device), []
    for folder in base.videos():
        imgs = base.frames(folder)
        gt = np.array([base.gt_label(p) for p in imgs])
        xy, conf = extract(pose, folder, imgs)
        found = conf.sum(1) > 0
        fps = video_fps(folder)
        base.MIN_RUN = alarm_frames(fps)
        cls = classify(model, windows(xy, conf >= KPT_CONF, fps), device)
        pred = np.where(found, np.isin(cls, ALARM_CLASSES).astype(int), -1)
        rows.append(base.video_row(folder, gt, pred))
        print(f"[eval] {folder.parent.name}/{folder.name}: {len(imgs)}프레임")
    base.summarize(rows)
    base.save_rows(rows, args.name)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--weights", default=str(paths.ROOT / "runs" / "seq" / "exp3_no_furniture_adl" / "best.pt"))
    parser.add_argument("--name", default="exp3_fps_alarm075s")
    main(parser.parse_args())
