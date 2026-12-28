"""실제 영상의 관절(cache_app.py 저장본)을 변환기마다 3D로 바꿔 떨림을 비교한다 (필터를 걸기 전 원래 출력).
걷기: 관절 가속도, 정강이 길이 변화 / 넘어짐: 골반이 내려가는 시점이 기준 모델보다 늦어졌는지.
실행: python scripts/compare_lift_real.py lift_walk lift_vel0 lift_vel1 lift_vel3 lift_vel10"""
import sys

import numpy as np
import torch

import eval_caucafall as base
from cache_app import CACHE
from sim3d import paths
from sim3d.lift import T_LIFT, lift_features, load_lifter, split_output
from sim3d.pose import KPT_CONF


def tracks(folder):
    """끊기지 않고 이어진 구간마다 (관절, 보임)."""
    d = np.load(CACHE / "orig_auto" / f"{folder.parent.name}_{folder.name.replace(' ', '_')}.npz")
    if len(d["pid"]) == 0:
        return [], 20.0
    keep = d["pid"] == np.bincount(d["pid"]).argmax()
    frame, xy, mask = d["frame"][keep], d["xy"][keep], d["conf"][keep] >= KPT_CONF
    cuts = np.where(np.diff(frame) != 1)[0] + 1
    return [s for s in zip(np.split(xy, cuts), np.split(mask, cuts)) if len(s[0]) >= T_LIFT + 10], float(d["fps"])


def predict(model, xy, mask, device):
    x = np.stack([lift_features(xy[i - T_LIFT:i], mask[i - T_LIFT:i]) for i in range(T_LIFT, len(xy) + 1)])
    with torch.no_grad():
        joints, hip = split_output(model(torch.from_numpy(x).to(device)).cpu())
    return joints.numpy(), hip.numpy()


def accel(joints, fps):
    return np.linalg.norm(np.diff(joints, 2, axis=0), axis=-1) * fps ** 2


def drop_time(hips, fps):
    """골반이 시작 높이의 60% 아래로 처음 내려간 시각(초)."""
    low = np.where(hips < 0.6 * np.median(hips[:10]))[0]
    return low[0] / fps if len(low) else np.nan


def measure(model, device):
    acc, legs, shin, drops = [], [], [], {}
    for f in base.videos():
        segs, fps = tracks(f)
        for k, (xy, mask) in enumerate(segs):
            if f.name != "Walk" and not f.name.startswith("Fall"):
                continue
            joints, hip = predict(model, xy, mask, device)
            if f.name == "Walk":
                a = accel(joints, fps)
                acc.append(a.ravel())
                legs.append(a[:, 13:17].ravel())
                bone = np.linalg.norm(joints[:, 13:15] - joints[:, 15:17], axis=-1)
                shin.append((bone.std(0) / bone.mean(0)).mean())
            else:
                drops[(str(f), k)] = drop_time(hip, fps)
    return np.median(np.concatenate(acc)), np.median(np.concatenate(legs)), 100 * np.mean(shin), drops


def main():
    device, ref = "cuda" if torch.cuda.is_available() else "cpu", None
    print("[real] 모델         걷기 관절 가속도  무릎·발목 가속도  정강이 길이 변화  넘어짐 지연(첫 모델 대비)")
    for name in sys.argv[1:]:
        a, l, s, drops = measure(load_lifter(paths.ROOT / "runs" / "lift" / name / "best.pt", device), device)
        ref = ref or drops
        late = np.array([drops[k] - ref[k] for k in drops])
        late = late[np.isfinite(late)]
        print(f"[real] {name:<11} {a:10.1f} m/s²  {l:12.1f} m/s²  {s:12.1f}%   중앙값 {1000 * np.median(late) if len(late) else 0:+.0f}ms ({len(late)}개)")


if __name__ == "__main__":
    main()
