"""2D→3D 변환기를 '움직임'까지 맞히게 학습한다. 이어지는 두 프레임을 함께 넣고, 위치 오차에 속도 오차를 더한다.
입력·모델 구조는 지금(lift_walk)과 같아 LIFT=이름 으로 바로 바꿔 끼울 수 있다. vel0 = 속도 오차 없이 같은 데이터로 학습한 비교 기준.
실행: python scripts/train_lift_motion.py --weights 0 1 3 10"""
import argparse

import numpy as np
import torch

import train_lift as tl
import train_seq as ts
from sim3d.lift import T_LIFT, Lifter, lift_features, split_output


def make_pair(rng, clips, names, augment):
    """같은 카메라·같은 노이즈의 이어지는 두 창 → 입력 2개, 정답 2개."""
    kpts, _ = clips[names[rng.integers(len(names))]]
    end, speed = int(rng.integers(1, len(kpts))), rng.uniform(*ts.SPEED) if augment else 1.0
    t = np.clip(end - speed * np.arange(T_LIFT + 1)[::-1], 0, len(kpts) - 1)
    i0 = np.floor(t).astype(int)
    a = (t - i0)[:, None, None]
    win = kpts[i0] * (1 - a) + kpts[np.minimum(i0 + 1, len(kpts) - 1)] * a
    camera = ts.random_camera(rng, kpts[:, 11:13, :2].mean((0, 1)))
    xy, mask = ts.project(win, camera)
    if rng.random() < tl.OCC_PROB:
        mask = tl.occlude(rng, mask, win, camera)
    xy, mask = ts.add_noise(rng, xy, mask), ts.drop_points(rng, mask) if augment else mask
    pts = [tl.target_3d(win[k], camera) for k in (-2, -1)]
    if augment and rng.random() < 0.5:
        flipped = [tl.flip_sample(xy, mask, j) for j, _ in pts]
        xy, mask, pts = flipped[0][0], flipped[0][1], [(f[2], h) for f, (_, h) in zip(flipped, pts)]
    x = [lift_features(xy[:-1], mask[:-1]), lift_features(xy[1:], mask[1:])]
    return np.stack(x), np.stack([np.append(j.reshape(-1), h) for j, h in pts]).astype(np.float32)


def make_set(clips, names, n, seed, augment):
    rng = np.random.default_rng(seed)
    X, Y = np.zeros((n, 2, T_LIFT * 51), np.float32), np.zeros((n, 2, 52), np.float32)
    for i in range(n):
        X[i], Y[i] = make_pair(rng, clips, names, augment)
        if (i + 1) % 100000 == 0:
            print(f"[motion] 표본 {i + 1}/{n}", flush=True)
    return torch.from_numpy(X), torch.from_numpy(Y)


def train(X, Y, weight, epochs, device, batch=512):
    torch.manual_seed(0)
    model = Lifter().to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)
    for _ in range(epochs):
        model.train()
        perm = torch.randperm(len(X))
        for i in range(0, len(X), batch):
            x, y = X[perm[i:i + batch]].to(device), Y[perm[i:i + batch]].to(device)
            pred = model(x.flatten(0, 1)).view_as(y)
            loss = (pred - y).abs().mean() + weight * ((pred[:, 1] - pred[:, 0]) - (y[:, 1] - y[:, 0])).abs().mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
        sched.step()
    return model.eval()


def report(name, model, X, Y, device):
    """위치 오차(cm)와 프레임 사이 움직임 오차(cm)."""
    with torch.no_grad():
        pred = model(X.flatten(0, 1).to(device)).cpu().view_as(Y)
    pj, yj = split_output(pred)[0], split_output(Y)[0]
    pos = (pj - yj).norm(dim=-1).mean() * 100
    vel = ((pj[:, 1] - pj[:, 0]) - (yj[:, 1] - yj[:, 0])).norm(dim=-1).mean() * 100
    print(f"[motion] {name:<11} 위치 오차 {pos:.2f}cm | 움직임 오차 {vel:.3f}cm/프레임", flush=True)


def main(a):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    tl.OCC_PROB = a.occ
    clips = ts.load_clips()
    val = ts.split_clips(sorted(clips))
    names = [n for n in sorted(clips) if n not in val]
    print(f"[motion] 학습 클립 {len(names)} / 검증 {len(val)}", flush=True)
    X, Y = make_set(clips, names, a.n, 0, True)
    Xv, Yv = make_set(clips, sorted(val), a.n_val, 1, False)
    for w in a.weights:
        name = f"lift_vel{w:g}"
        model = train(X, Y, w, a.epochs, device)
        report(name, model, Xv, Yv, device)
        (tl.OUT / name).mkdir(parents=True, exist_ok=True)
        torch.save({"model": model.state_dict(), "t": T_LIFT}, tl.OUT / name / "best.pt")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--weights", type=float, nargs="+", default=[0, 1, 3, 10], help="속도 오차의 비중 (0 = 비교 기준)")
    p.add_argument("--occ", type=float, default=0.8)
    p.add_argument("--n", type=int, default=300000)
    p.add_argument("--n-val", type=int, default=20000)
    p.add_argument("--epochs", type=int, default=30)
    main(p.parse_args())
