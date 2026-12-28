"""바닥 진단: 걷는 사람의 발·골반·어깨·코 위치로 카메라 높이·각도를 구하고, 경보 순간 머리가 바닥에서 얼마나 높은지 잰다.
가정: 사람 키 1.70m, 카메라 좌우 기울기 없음. 판정은 바꾸지 않는다. cache_app.py 결과가 필요하다.
머리 높이 = 머리가 발(몸에서 가장 가까운 바닥) 바로 위에 있다고 볼 때의 높이 → 누운 사람도 0은 아니지만 낮게 나온다.
실행: python scripts/diagnose_floor.py"""
import numpy as np
import torch
from scipy.optimize import least_squares

import eval_caucafall as base
from cache_app import CACHE
from fallguard.classify import WEIGHTS
from fallguard.model import load_model
from replay_app import replay
from sim3d.pose import KPT_CONF

W, H = 720, 480                                              # CAUCAFall 원본 크기
SCALE = {"orig_auto": 1, "240_auto": 2, "360_x4v3": 3}       # 저장한 좌표 ÷ 원본 좌표
BODY = {(0,): 1.58, (5, 6): 1.39, (11, 12): 0.90}            # 키 1.70m일 때 코·어깨·골반 높이(m)
ANKLE = 0.08


def load(name, folder):
    d = dict(np.load(CACHE / name / f"{folder.parent.name}_{folder.name.replace(' ', '_')}.npz"))
    d["xy"] = d["xy"] / SCALE[name]
    return d


def standing(xy, conf):
    """서 있는 프레임: 필요한 관절이 다 보이고 코 → 어깨 → 골반 → 무릎 → 발목 순서로 내려간다."""
    ys = np.stack([xy[:, k, 1].mean(1) for k in ([0], [5, 6], [11, 12], [13, 14], [15, 16])], 1)
    inside = (xy[:, 15:17, 1] < H - 5).all(1) & (xy[:, 0, 1] > 5)
    return (conf[:, [0, 5, 6, 11, 12, 15, 16]] > 0.5).all(1) & (np.diff(ys, axis=1) > 0).all(1) & inside


def ray(uv, pitch, focal):
    """화면 점 → 시선 방향 (오른쪽, 앞, 위)."""
    x, y = (uv[..., 0] - W / 2) / focal, (uv[..., 1] - H / 2) / focal
    return x, np.cos(pitch) - y * np.sin(pitch), -np.sin(pitch) - y * np.cos(pitch)


def ground_dist(uv, cam, z=0.0):
    """시선이 높이 z인 수평면과 만나는 앞쪽 거리(m). 만나지 않으면 nan."""
    pitch, height, focal = cam
    _, fwd, up = ray(uv, pitch, focal)
    return np.where(up < -1e-3, (height - z) * fwd / np.maximum(-up, 1e-3), np.nan)


def height_at(uv, dist, cam):
    """앞쪽 거리 dist에 있는 점이라고 볼 때의 높이(m)."""
    pitch, height, focal = cam
    _, fwd, up = ray(uv, pitch, focal)
    return height + dist * up / np.maximum(fwd, 1e-3)


def residual(cam, xy):
    dist = np.nan_to_num(ground_dist(xy[:, 15:17].mean(1), cam, ANKLE), nan=50.0)
    return np.concatenate([height_at(xy[:, list(k)].mean(1), dist, cam) - z for k, z in BODY.items()])


def fit(xy):
    """(각도 rad, 높이 m, 초점거리 px)와 몸 높이 오차(m)."""
    best = None
    for pitch in (10, 25, 40):
        for hfov in (55, 80):
            x0 = [np.radians(pitch), 2.3, W / 2 / np.tan(np.radians(hfov) / 2)]
            r = least_squares(residual, x0, args=(xy,), loss="soft_l1", f_scale=0.1, x_scale=[0.1, 0.5, 100],
                              bounds=([-0.2, 0.8, W / 2 / np.tan(np.radians(110) / 2)], [1.3, 5.0, W / 2 / np.tan(np.radians(30) / 2)]))
            best = r if best is None or r.cost < best.cost else best
    return best.x, float(np.median(np.abs(residual(best.x, xy))))


def text(cam):
    return f"각도 {np.degrees(cam[0]):4.1f}도, 높이 {cam[1]:.2f}m, 가로 화각 {np.degrees(2 * np.arctan(W / 2 / cam[2])):4.1f}도"


def calibrate():
    """사람(폴더)마다 카메라를 따로 구해 서로 비슷한지도 확인한다."""
    walk = {}
    for f in base.videos():
        if f.name == "Walk":
            d = load("orig_auto", f)
            walk[f.parent.name] = d["xy"][standing(d["xy"], d["conf"])]
    allxy = np.concatenate(list(walk.values()))
    cam, err = fit(allxy)
    print(f"[floor] 전체 {len(allxy)}프레임: {text(cam)}, 몸 높이 오차 중앙값 {100 * err:.0f}cm")
    cams = {}
    for name, xy in sorted(walk.items()):
        cams[name], e = fit(xy) if len(xy) >= 30 else (cam, float("nan"))
        print(f"[floor]   {name:<11} {len(xy):4d}프레임: {text(cams[name])}, 오차 {100 * e:.0f}cm")
    return cam, cams


def head_height(d, start, cam):
    """경보 판정이 시작된 뒤 1초 동안 머리(코·눈·귀, 안 보이면 어깨)의 높이 중앙값(m)."""
    pick = (d["frame"] >= start) & (d["frame"] <= start + float(d["fps"]))
    out = []
    for xy, conf in zip(d["xy"][pick], d["conf"][pick]):
        seen = conf >= KPT_CONF
        head = [k for k in range(5) if seen[k]] or [k for k in (5, 6) if seen[k]]
        if head and seen.any():
            dist = np.nanmin(ground_dist(xy[seen], cam))
            out.append(height_at(xy[head].mean(0), dist, cam))
    return float(np.median(out)) if out else float("nan")


def collect(name, cams, model, device):
    """첫 🔴 경보마다 (낙상 영상인지, 영상 이름, 머리 높이)."""
    rows = []
    for f in base.videos():
        red = [a for a in replay(CACHE / name / f"{f.parent.name}_{f.name.replace(' ', '_')}.npz", model, device) if a["ev"] == "fall"]
        if red:
            rows.append((f.name.startswith("Fall"), f"{f.parent.name}/{f.name}", head_height(load(name, f), red[0]["frame"], cams[f.parent.name])))
    return rows


def show(name, rows):
    fall = np.array([h for ok, _, h in rows if ok])
    print(f"\n[floor] {name}: 진짜 낙상 {len(fall)}건 머리 높이 중앙값 {np.nanmedian(fall):.2f}m, 90%가 {np.nanpercentile(fall, 90):.2f}m 아래, 최대 {np.nanmax(fall):.2f}m")
    for ok, video, h in sorted(rows, key=lambda r: -r[2]):
        if not ok:
            print(f"[floor]   오경보 {video:<28} 머리 {h:.2f}m → 이보다 높은 진짜 낙상 {int((fall >= h).sum())}건")
    top = sorted([(h, v) for ok, v, h in rows if ok], reverse=True)[:5]
    print("[floor]   머리가 높게 나온 진짜 낙상: " + ", ".join(f"{v} {h:.2f}" for h, v in top))


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    cam, cams = calibrate()
    model = load_model(WEIGHTS, device)
    for name in SCALE:
        show(name + " (공통 카메라)", collect(name, dict.fromkeys(cams, cam), model, device))


if __name__ == "__main__":
    main()
