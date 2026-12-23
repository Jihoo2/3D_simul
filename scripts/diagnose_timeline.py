"""영상 한 개를 앱과 같은 방식(기본값 그대로)으로 돌리며 프레임별 판단을 그래프로 저장 (진단 전용).
GRU 4클래스 확률, 보이는 관절 수, 3D 골반 높이, 경보 시점 + 주요 장면.
사용: PYTHONPATH=src python scripts/diagnose_timeline.py <CAUCAFall 동작 폴더> [...]"""
import sys
from pathlib import Path

import cv2
import matplotlib
import numpy as np
import torch

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from ultralytics import YOLO  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import eval_app as ea  # noqa: E402  (read_frames, seq.video_fps)
from sim3d import paths  # noqa: E402
from sim3d.lift import LIFT_WEIGHTS, lift_person, load_lifter  # noqa: E402
from sim3d.pose import KPT_CONF, POSE, tracked_people  # noqa: E402
from sim3d.track import TRACKER, get_person  # noqa: E402
from fallguard.alarm import flush_alarm  # noqa: E402
from fallguard.classify import WEIGHTS  # noqa: E402
from fallguard.model import load_model  # noqa: E402
from fallguard.person import new_person, update_person  # noqa: E402

OUT = paths.ROOT / "runs" / "diag" / "timeline"
NAMES = ["normal", "falling", "fallen", "floor"]


def empty_row():
    return {"vis": 0, "probs": [np.nan] * 4, "hip": np.nan}


def step(p, xy, conf, model, lifter, device, fps, i):
    """한 사람 한 프레임: 판단 갱신 + 기록할 값. (새 경보 또는 None, 기록)"""
    ev = update_person(p, xy, conf, model, fps, device, None, i)
    row = empty_row()
    row["vis"] = int((conf >= KPT_CONF).sum())
    if p["shown"][-1] is not None:
        row["probs"] = list(p["probs"][-1])
    lifted = lift_person(lifter, p["buffer"], device)
    if lifted is not None:
        row["hip"] = float(lifted[1])
    return ev, row


def run(folder, model, lifter, device):
    """앱과 같은 순서로 영상을 처리하며 프레임별 기록과 경보 시점을 모은다 (첫 번째 사람 기준)."""
    frames, fps = ea.read_frames(folder), ea.seq.video_fps(folder)
    pose, people, rows, events = YOLO(POSE), {}, [], []
    for i, frame in enumerate(frames):
        found = tracked_people(pose.track(frame, imgsz=960, conf=0.25, persist=True, tracker=TRACKER, verbose=False)[0])
        active, row = {f[0] for f in found}, empty_row()
        for pid, box, xy, conf in found[:1]:
            p = get_person(people, pid, box, i, fps, active, lambda: new_person(fps))
            p["box"] = box
            ev, row = step(p, xy, conf, model, lifter, device, fps, i)
            if ev:
                events.append((i, ev))
        rows.append(row)
    for p in people.values():
        events += [(len(frames) - 1, ev) for ev in flush_alarm(p["alarm"], p["probs"], fps)]
    return frames, fps, rows, events


def plot(name, fps, rows, events):
    t = np.arange(len(rows)) / fps
    P = np.array([r["probs"] for r in rows], float)
    fig, ax = plt.subplots(3, 1, figsize=(10, 7), sharex=True)
    for k, n in enumerate(NAMES):
        ax[0].plot(t, P[:, k], label=n)
    ax[0].legend(loc="upper left")
    ax[0].set_ylabel("GRU prob")
    ax[1].plot(t, [r["vis"] for r in rows])
    ax[1].axhline(9, ls="--", c="gray")
    ax[1].set_ylabel("visible kpts")
    ax[2].plot(t, [r["hip"] for r in rows])
    ax[2].set_ylabel("3D hip height (m)")
    ax[2].set_xlabel("sec")
    for f, ev in events:
        for a in ax:
            a.axvline(f / fps, c="r" if ev == "fall" else "orange")
    fig.suptitle(f"{name}  events={events}")
    fig.tight_layout()
    fig.savefig(OUT / f"{name}_timeline.png", dpi=80)
    plt.close(fig)


def sheet(name, frames, rows, events):
    picks = sorted(set(np.linspace(0, len(frames) - 1, 8).astype(int)) | {f for f, _ in events})[:12]
    tiles = []
    for f in picks:
        img = cv2.resize(frames[f], (320, 240))
        cv2.putText(img, f"f{f} vis{rows[f]['vis']} hip{rows[f]['hip']:.2f}", (5, 20), 0, 0.55, (0, 255, 255), 2)
        tiles.append(img)
    while len(tiles) % 4:
        tiles.append(np.zeros_like(tiles[0]))
    cv2.imwrite(str(OUT / f"{name}_frames.jpg"), np.vstack([np.hstack(tiles[k:k + 4]) for k in range(0, len(tiles), 4)]))


def summary(name, fps, rows, events):
    hip = np.array([r["hip"] for r in rows], float)
    print(f"[diag] {name}: 프레임 {len(rows)} ({len(rows) / fps:.1f}초) | 경보 {events} | "
          f"3D 골반 최저 {np.nanmin(hip):.2f}m | 관절 9개 미만 프레임 {sum(r['vis'] < 9 for r in rows)}")


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, lifter = load_model(WEIGHTS, device), load_lifter(LIFT_WEIGHTS, device)
    OUT.mkdir(parents=True, exist_ok=True)
    for arg in sys.argv[1:]:
        folder = Path(arg)
        name = f"{folder.parent.name}_{folder.name}".replace(" ", "_")
        frames, fps, rows, events = run(folder, model, lifter, device)
        plot(name, fps, rows, events)
        sheet(name, frames, rows, events)
        summary(name, fps, rows, events)


if __name__ == "__main__":
    main()
