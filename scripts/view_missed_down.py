"""어떤 알림도 안 울린 '누운 채 끝난 낙상'을 눈으로 확인하는 그림 (RESULTS 51). 학원 PC에서만 보고 밖으로 올리지 않는다.
한 줄에 영상 하나, 넘어지기 전부터 끝까지 고르게 8장. 관절만 그리므로 얼굴·배경은 나오지 않는다.
사용: python scripts/view_missed_down.py   → outputs/missed_down.jpg"""
import contextlib
import io

import cv2
import numpy as np
import torch

import classify_misses as cm
import diagnose_down as dd
import replay_down as rd
from sim3d.draw import draw_skeleton
from sim3d.paths import ROOT

COLS, SIZE = 8, 200


def cell(frame, box):
    """관절만 그린 칸. box = 영상 전체에서 사람이 움직인 범위 (칸마다 같은 축척)"""
    img = np.full((SIZE, SIZE, 3), 30, np.uint8)
    if frame is None:
        cv2.putText(img, "not seen", (50, 100), 0, 0.6, (120, 120, 120), 1)
        return img
    xy, mask = frame
    scale = (SIZE - 20) / max(box[2] - box[0], box[3] - box[1], 1)
    pts = (xy - box[:2]) * scale + 10
    draw_skeleton(img, np.array([0, 0, 1, 1]), pts, mask, (80, 200, 255))
    return img


def row(number, log, n):
    pts = np.concatenate([xy[m] for xy, m in log.values() if m.any()])
    box = np.array([*pts.min(0), *pts.max(0)])
    cells = [cell(log.get(int(k)), box) for k in np.linspace(0, n - 1, COLS)]
    cv2.putText(cells[0], str(number), (6, 30), 0, 1, (0, 255, 255), 2)
    return np.hstack(cells)


def main():
    with contextlib.redirect_stdout(io.StringIO()):
        falls = [p for tag, p in rd.fall_items("cuda" if torch.cuda.is_available() else "cpu") if tag == "낙상 | 누운 채 끝남"]
    rows = []
    for p in falls:
        log, fps, n = cm.track(p)
        real, extra = rd.extended(log, n, fps)
        if dd.watch(real + extra, fps) is None:
            rows.append(row(len(rows) + 1, log, n))
            print(f"{len(rows):2d}  {p.parent.name}  {n / fps:.1f}초")
    out = ROOT / "outputs" / "missed_down.jpg"
    cv2.imwrite(str(out), np.vstack(rows) if rows else np.zeros((SIZE, SIZE, 3), np.uint8))
    print("그림:", out)


if __name__ == "__main__":
    main()
