"""2D→3D 변환기 학습: GMDCSA kpts3d를 무작위 가상 카메라로 투영해 (2D 창 → 3D 관절) 쌍을 만든다.
검증은 GRU와 같은 클립 분할(train_seq.split_clips). 결과: runs/lift/{name}/best.pt
사용: python scripts/train_lift.py --name lift_v1"""
import argparse

import numpy as np
import torch

import train_seq as ts
from sim3d import paths
from sim3d.kpt_seq import FLIP_IDX
from sim3d.lift import T_LIFT, Lifter, lift_features, split_output
from sim3d.occlusion import visible

OCC_PROB, OCC_KEEP = 0.0, 0.15   # --occ: 몸 가려짐을 넣을 학습 샘플 비율 / 가려져도 검출기가 맞히는 비율
EVAL_OCC = False                 # 평가셋에 가려짐 적용 (v1·v2 비교용)

OUT = paths.ROOT / "runs" / "lift"
UP = np.array([0, 0, 1.0])
STATE_NAMES = {0: "정상", 1: "넘어지는 중", 2: "쓰러짐"}


def view_frame(camera):
    right = camera[1][0]
    fwd = np.array([camera[1][2][0], camera[1][2][1], 0.0])
    return np.stack([right, UP, -fwd / np.linalg.norm(fwd)])


def lift_window(kpts, end, speed):
    t = np.clip(end - speed * np.arange(T_LIFT)[::-1], 0, len(kpts) - 1)
    i0 = np.floor(t).astype(int)
    i1 = np.minimum(i0 + 1, len(kpts) - 1)
    a = (t - i0)[:, None, None]
    return kpts[i0] * (1 - a) + kpts[i1] * a


def target_3d(pts, camera):
    root = pts[11:13].mean(0)
    return (pts - root) @ view_frame(camera).T, root[2]


def flip_sample(xy, mask, j3):
    xy = xy.copy()
    xy[..., 0] = ts.IMG_W - xy[..., 0]
    return xy[:, FLIP_IDX], mask[:, FLIP_IDX], j3[FLIP_IDX] * [-1, 1, 1]


def occlude(rng, mask, win, camera):
    """몸에 가려진 관절을 '안 보임'으로 바꾼다 (일부는 검출기가 추측해 맞히듯 남김)."""
    hidden = ~visible(win, camera[0]) & (rng.random(mask.shape) >= OCC_KEEP)
    return mask & ~hidden


def make_sample(rng, clips, names, augment):
    kpts, states = clips[names[rng.integers(len(names))]]
    end = int(rng.integers(len(kpts)))
    win = lift_window(kpts, end, rng.uniform(*ts.SPEED) if augment else 1.0)
    camera = ts.random_camera(rng, kpts[:, 11:13, :2].mean((0, 1)))
    xy, mask = ts.project(win, camera)
    j3, height = target_3d(win[-1], camera)
    if (augment and rng.random() < OCC_PROB) or (not augment and EVAL_OCC):
        mask = occlude(rng, mask, win, camera)
    if augment:
        xy, mask = ts.add_noise(rng, xy, mask), ts.drop_points(rng, mask)
        if rng.random() < 0.5:
            xy, mask, j3 = flip_sample(xy, mask, j3)
    y = np.concatenate([j3.reshape(-1), [height]]).astype(np.float32)
    return lift_features(xy, mask), y, int(states[end])


def make_set(clips, names, n, seed, augment):
    rng = np.random.default_rng(seed)
    X, Y, S = zip(*(make_sample(rng, clips, names, augment) for _ in range(n)))
    return np.stack(X), np.stack(Y), np.array(S)


def mpjpe_cm(pred, y):
    pj, _ = split_output(pred)
    tj, _ = split_output(y)
    return (pj - tj).norm(dim=-1).mean(-1) * 100


def train(model, Xtr, Ytr, epochs, device, batch=512):
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)
    X, Y = torch.from_numpy(Xtr).to(device), torch.from_numpy(Ytr).to(device)
    for ep in range(epochs):
        model.train()
        perm = torch.randperm(len(X), device=device)
        for i in range(0, len(X), batch):
            idx = perm[i:i + batch]
            loss = (model(X[idx]) - Y[idx]).abs().mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
        sched.step()
        if (ep + 1) % 5 == 0:
            print(f"[lift] epoch {ep + 1}/{epochs} 학습 손실 {loss.item():.4f}", flush=True)


def report(model, Xva, Yva, Sva, Ytr, device):
    model.eval()
    with torch.no_grad():
        pred = model(torch.from_numpy(Xva).to(device)).cpu()
    y = torch.from_numpy(Yva)
    err = mpjpe_cm(pred, y)
    base = mpjpe_cm(torch.from_numpy(Ytr.mean(0))[None].expand_as(y), y)
    h_err = (pred[:, 51] - y[:, 51]).abs().mean() * 100
    print(f"[lift] 검증 MPJPE {err.mean():.1f} cm (평균 자세 기준선 {base.mean():.1f} cm), 골반 높이 오차 {h_err:.1f} cm")
    for s, name in STATE_NAMES.items():
        m = torch.from_numpy(Sva == s)
        if m.any():
            print(f"[lift]   {name:8s} {err[m].mean():5.1f} cm  (기준선 {base[m].mean():5.1f}, {int(m.sum())}개)")


def main(a):
    global OCC_PROB, EVAL_OCC
    OCC_PROB = a.occ
    device = "cuda" if torch.cuda.is_available() else "cpu"
    clips = ts.load_clips()
    names = sorted(clips)
    val = ts.split_clips(names)
    train_names, val_names = [n for n in names if n not in val], sorted(val)
    print(f"[lift] 학습 클립 {len(train_names)}개, 검증 클립 {len(val_names)}개 — 데이터 생성 중…", flush=True)
    ts.STEEP_PROB = a.steep
    Xtr, Ytr, _ = make_set(clips, train_names, a.n, a.seed, True)
    ts.STEEP_PROB = 0.0                # 기본 검증셋은 예전과 같은 카메라 (비교용)
    Xva, Yva, Sva = make_set(clips, val_names, a.n_val, a.seed + 1, False)
    model = Lifter().to(device)
    train(model, Xtr, Ytr, a.epochs, device)
    report(model, Xva, Yva, Sva, Ytr, device)
    EVAL_OCC = True
    Xvo, Yvo, Svo = make_set(clips, val_names, a.n_val, a.seed + 1, False)
    print("[lift] --- 가려짐 시험셋 ---")
    report(model, Xvo, Yvo, Svo, Ytr, device)
    EVAL_OCC, ts.STEEP_PROB = False, 1.0
    Xvs, Yvs, Svs = make_set(clips, val_names, a.n_val, a.seed + 1, False)
    print("[lift] --- 높은 카메라 시험셋 ---")
    report(model, Xvs, Yvs, Svs, Ytr, device)
    (OUT / a.name).mkdir(parents=True, exist_ok=True)
    torch.save({"model": model.state_dict(), "t": T_LIFT}, OUT / a.name / "best.pt")
    print(f"[lift] → {OUT / a.name / 'best.pt'}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--name", default="lift_v1")
    p.add_argument("--n", type=int, default=300000)
    p.add_argument("--n-val", type=int, default=20000)
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--occ", type=float, default=0.0, help="몸 가려짐을 넣을 학습 샘플 비율 (0~1)")
    p.add_argument("--steep", type=float, default=0.0, help="높은 카메라(천장 모서리)로 만들 학습 샘플 비율 (0~1)")
    main(p.parse_args())
