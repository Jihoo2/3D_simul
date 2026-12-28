"""카메라 자동 계산 검증 2: 정답을 아는 가상 카메라. CMU 모캡의 실제 걸음을 무작위 카메라로 찍어(관절 노이즈 포함)
카메라를 구하고, 계산에 쓰지 않은 걸음에서 1초 동안 이동한 거리를 정답과 비교한다.
실행: python scripts/eval_camera_synth.py"""
import numpy as np

import train_seq as ts
from sim3d.camera_auto import ANKLE, DEFAULT, FIT_AT, fit, ground_dist, is_standing, to_unit

W, H, STEP = ts.IMG_W, ts.IMG_H, 30          # 30프레임 = 1초
ROOM, N_CAM, N_WALK = 1.5, 100, 12           # 걸음마다 방 가운데에서 최대 1.5m 옮겨 놓음 / 카메라 수 / 카메라마다 걸음 수


def walks():
    """1초에 0.4m 이상 움직이는 CMU 클립의 3D 관절."""
    out = []
    for name, (kpts, _) in ts.load_clips().items():
        hip = kpts[:, 11:13, :2].mean(1)
        if name.startswith("cmu") and len(kpts) > 2 * STEP and np.median(np.linalg.norm(hip[STEP:] - hip[:-STEP], axis=1)) > 0.4:
            out.append(kpts)
    return out


def shoot(rng, kpts, camera):
    """걸음 하나를 방 안에 놓고 찍는다 → (단위 좌표, 서 있는 프레임, 발의 실제 바닥 위치)."""
    a = rng.uniform(0, 2 * np.pi)
    turn = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
    k = kpts[rng.integers(max(1, len(kpts) - 5 * STEP)):][:5 * STEP].copy()
    k[..., :2] = (k[..., :2] - k[:, 11:13, :2].mean((0, 1))) @ turn.T + rng.uniform(-ROOM, ROOM, 2)
    xy, inside = ts.project(k, camera)
    xy = ts.add_noise(rng, xy, inside)
    ok = np.array([is_standing(p, m.astype(float), H) for p, m in zip(xy, inside)], bool)
    return to_unit(xy, W, H), ok, k[:, 15:17, :2].mean(1)


def floor_xy(uv, cam):
    """발 화면 위치 → 계산한 바닥 위치(좌우, 앞) m."""
    feet = uv[:, 15:17].mean(1)
    focal, th = 0.5 / np.tan(np.radians(cam[2]) / 2), np.radians(cam[1])
    z = ground_dist(feet, cam, ANKLE)
    return np.stack([z * (feet[:, 0] / focal) / (np.cos(th) - feet[:, 1] / focal * np.sin(th)), z], 1)


def moved(pos, ok):
    pair = ok[STEP:] & ok[:-STEP]
    return np.linalg.norm(pos[STEP:] - pos[:-STEP], axis=1)[pair]


def errors(shots, cam):
    """1초 이동 거리의 (계산 ÷ 정답) 비율들."""
    est = np.concatenate([moved(floor_xy(uv, cam), ok) for uv, ok, _ in shots])
    true = np.concatenate([moved(gt, ok) for _, ok, gt in shots])
    return est[true > 0.3] / true[true > 0.3]


def true_camera(camera):
    pos, R, focal = camera
    return pos[2], np.degrees(np.arcsin(-R[2][2])), np.degrees(2 * np.arctan(W / 2 / focal))


def one_camera(rng, clips):
    """카메라 하나: 걸음 절반으로 계산하고 나머지 절반으로 확인."""
    camera = ts.random_camera(rng, np.zeros(2))
    shots = [shoot(rng, clips[rng.integers(len(clips))], camera) for _ in range(N_WALK)]
    use, test = shots[::2], shots[1::2]
    pts = np.concatenate([uv[ok][::5] for uv, ok, _ in use])[:FIT_AT[-1]]
    if len(pts) < FIT_AT[0] or sum(len(moved(gt, ok)) for _, ok, gt in test) < STEP:
        return None
    cam, err = fit(pts)
    return {"true": true_camera(camera), "auto": cam, "err": err, "r_auto": errors(test, cam), "r_base": errors(test, DEFAULT)}


def show(name, ratios):
    off = np.array([np.median(np.abs(r - 1)) for r in ratios])
    print(f"[synth] {name:<14} 거리 오차 중앙값 {100 * np.median(off):5.1f}% | 카메라 90%에서 {100 * np.percentile(off, 90):5.1f}% 이하 | "
          f"계산 ÷ 정답 {np.median([np.median(r) for r in ratios]):.2f}")


def main():
    rng, clips = np.random.default_rng(0), walks()
    print(f"[synth] 걷는 클립 {len(clips)}개")
    done = [r for r in (one_camera(rng, clips) for _ in range(N_CAM)) if r and len(r["r_auto"])]
    t, a = np.array([r["true"] for r in done]), np.array([r["auto"] for r in done])
    print(f"[synth] 카메라 {len(done)}대 (전신이 충분히 보인 것), 몸 높이 오차 중앙값 {100 * np.median([r['err'] for r in done]):.1f}cm")
    print("[synth] 카메라 오차 중앙값: 높이 {:.2f}m, 각도 {:.1f}도, 화각 {:.1f}도".format(*np.median(np.abs(a - t), 0)))
    show("가정값", [r["r_base"] for r in done])
    show("자동 계산", [r["r_auto"] for r in done])


if __name__ == "__main__":
    main()
