"""앱 평가(eval_app)의 검출 결과를 영상마다 저장한다. 판단만 바꾸는 실험을 replay_app.py로 몇 분 안에 반복하려고.
회전 재검출은 상태 조건에 안 맞는 후보도 표시해 함께 저장한다 (조건은 다시 돌릴 때 적용).
사용: DEGRADE=360 python scripts/cache_app.py --sr x4v3   (환경변수·옵션은 eval_app과 같음)"""
import argparse

import numpy as np
import torch
from ultralytics import YOLO

import eval_app as ea
import eval_caucafall as base
from fallguard.classify import WEIGHTS
from fallguard.model import load_model
from fallguard.person import is_falling, new_person, update_person
from sim3d import paths
from sim3d.enhance import resolve_sr, upscale_frame
from sim3d.pose import POSE, rescue_lost, rotate_on, tracked_people
from sim3d.track import TRACKER, forget_old, get_person, lost_pid

CACHE = paths.ROOT / "runs" / "eval" / "app_cache"


def cache_dir(sr_mode):
    return CACHE / f"{ea.DEGRADE or 'orig'}_{sr_mode}"


def detect(pose, big, people, i, fps, sr_name):
    """한 프레임의 (사람 목록, 회전 재검출 여부)."""
    found = tracked_people(pose.track(big, imgsz=960, conf=0.25, persist=True, tracker=TRACKER, verbose=False)[0])
    lost = lost_pid(people, i, fps) if rotate_on(sr_name) and not found else None
    if lost is None:
        return found, False
    return rescue_lost(pose, big, lost, people[lost]["box"]), True


def run(folder, model, device, sr_mode):
    frames, fps = ea.read_frames(folder), ea.seq.video_fps(folder)
    sr_name = resolve_sr(sr_mode, frames[0].shape[0])
    sr = ea.cached_sr(sr_name, device) if sr_name else None
    pose, people, rows = YOLO(POSE), {}, []
    for i, frame in enumerate(frames):
        found, rescued = detect(pose, upscale_frame(sr, frame, i) if sr else frame, people, i, fps, sr_name)
        rows += [(i, pid, rescued, box, xy, conf) for pid, box, xy, conf in found]
        if rescued:
            found = [f for f in found if is_falling(people[f[0]])]
        active = {f[0] for f in found}
        for pid, box, xy, conf in found:
            p = get_person(people, pid, box, i, fps, active, lambda: new_person(fps))
            p["box"] = box
            update_person(p, xy, conf, model, fps, device, None, i)
        forget_old(people, i, fps)
    return rows, fps, len(frames)


def save(path, rows, fps, n):
    col = lambda k, shape: np.array([r[k] for r in rows]).reshape(len(rows), *shape)
    np.savez(path, frame=col(0, ()), pid=col(1, ()), rescued=col(2, ()), box=col(3, (4,)),
             xy=col(4, (17, 2)), conf=col(5, (17,)), fps=fps, n=n)


def main(sr_mode):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, out = load_model(WEIGHTS, device), cache_dir(sr_mode)
    out.mkdir(parents=True, exist_ok=True)
    for k, folder in enumerate(base.videos(), 1):
        path = out / f"{folder.parent.name}_{folder.name.replace(' ', '_')}.npz"
        if not path.exists():
            save(path, *run(folder, model, device, sr_mode))
        if k % 10 == 0:
            print(f"[cache] {out.name} {k}/100", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--sr", default="auto")
    main(parser.parse_args().sr)
