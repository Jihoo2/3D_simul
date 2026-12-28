"""카메라 자동 계산 검증: 다섯 사람으로 카메라를 구하고, 쓰지 않은 다른 다섯 사람으로 가정값과 비교한다.
몸 높이 오차(코·어깨·골반이 실제 높이와 다른 정도)와 걷는 속도(사람은 보통 1.0~1.5m/s)를 본다.
실행: python scripts/eval_camera.py"""
import numpy as np

import eval_caucafall as base
from cache_app import CACHE
from sim3d.camera_auto import ANKLE, DEFAULT, EVERY, FIT_AT, body_errors, fit, ground_dist, is_standing, to_unit

W, H = 720, 480


def walks():
    """사람마다 (서 있는 프레임의 단위 좌표, 프레임 번호, fps)."""
    out = {}
    for f in base.videos():
        if f.name == "Walk":
            d = np.load(CACHE / "orig_auto" / f"{f.parent.name}_Walk.npz")
            ok = np.array([is_standing(xy, conf, H) for xy, conf in zip(d["xy"], d["conf"])], bool)
            out[f.parent.name] = (to_unit(d["xy"][ok], W, H), d["frame"][ok], float(d["fps"]))
    return out


def speeds(xy, frame, fps, cam):
    """1초 사이 바닥에서 움직인 거리(m/s)."""
    feet = xy[:, 15:17].mean(1)
    z = ground_dist(feet, cam, ANKLE)
    focal, th = 0.5 / np.tan(np.radians(cam[2]) / 2), np.radians(cam[1])
    x = z * (feet[:, 0] / focal) / (np.cos(th) - feet[:, 1] / focal * np.sin(th))
    pos = np.stack([x, z], 1)
    late = np.searchsorted(frame, frame + round(fps))
    pairs = [(i, j) for i, j in enumerate(late) if j < len(frame) and frame[j] - frame[i] == round(fps)]
    return [float(np.linalg.norm(pos[j] - pos[i])) for i, j in pairs]


def score(name, cam, people):
    err = np.concatenate([np.abs(body_errors(xy, cam)) for xy, _, _ in people])
    v = np.concatenate([speeds(*p, cam) for p in people])
    print(f"[camera] {name:<18} 높이 {cam[0]:.2f}m 각도 {cam[1]:4.1f}도 화각 {cam[2]:5.1f}도 | 몸 높이 오차 중앙값 {100 * np.median(err):5.1f}cm, "
          f"90% {100 * np.percentile(err, 90):5.1f}cm | 걷는 속도 중앙값 {np.median(v):.2f}m/s")


def main():
    data = walks()
    names = sorted(data)
    for k, (use, test) in enumerate([(names[::2], names[1::2]), (names[1::2], names[::2])], 1):
        pts = np.concatenate([data[n][0][::EVERY] for n in use])[:FIT_AT[-1]]
        cam, _ = fit(pts)
        people = [data[n] for n in test]
        print(f"[camera] {k}회: {len(use)}명 {len(pts)}개로 계산 → 다른 {len(test)}명으로 확인")
        score("지금 앱의 가정값", DEFAULT, people)
        score("자동 계산", cam, people)


if __name__ == "__main__":
    main()
