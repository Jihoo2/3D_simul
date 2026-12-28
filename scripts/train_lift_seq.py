"""2D→3D 변환기 v3 실험: 앞뒤를 함께 보는 모델(양방향 GRU, 27프레임 = 0.9초)이 27프레임 자세를 한꺼번에 낸다.
화면은 이미 0.7초 늦게 보내므로 뒤 프레임을 볼 수 있다 (화면 전용, 경보 판단에는 쓰지 않음).
학습: 위치 오차 + 속도 오차. 비교: 지금 모델(lift_walk), 지금 모델 + 앱의 앞뒤 평균.
실행: python scripts/train_lift_seq.py --weights 0 3"""
import argparse

import numpy as np
import torch
import torch.nn as nn

import compare_lift_real as real
import eval_caucafall as base
import train_lift as tl
import train_seq as ts
from sim3d import paths
from sim3d.kpt_seq import TARGET_FPS, frame_centers, normalize
from sim3d.lift import load_lifter, split_output

T = 27
MID = T // 2


class SeqLifter(nn.Module):
    def __init__(self, hidden=256):
        super().__init__()
        self.inp = nn.Linear(85, hidden)
        self.gru = nn.GRU(hidden, hidden, num_layers=2, batch_first=True, dropout=0.1, bidirectional=True)
        self.out = nn.Linear(2 * hidden, 52)

    def forward(self, x):
        return self.out(self.gru(torch.relu(self.inp(x)))[0])


def seq_features(xy, mask):
    """프레임마다 85개: 창 기준 좌표(몸의 이동) 34 + 몸 중심 기준 좌표(자세) 34 + 보임 17."""
    whole = normalize(xy, mask)
    body = np.where(mask[..., None], whole - frame_centers(whole, mask)[:, None], 0.0)
    return np.concatenate([whole.reshape(T, -1), body.reshape(T, -1), mask], -1).astype(np.float32)


def make_sample(rng, clips, names, augment):
    kpts, _ = clips[names[rng.integers(len(names))]]
    speed = rng.uniform(*ts.SPEED) if augment else 1.0
    t = np.clip(rng.integers(len(kpts)) + speed * (np.arange(T) - MID), 0, len(kpts) - 1)
    i0 = np.floor(t).astype(int)
    a = (t - i0)[:, None, None]
    win = kpts[i0] * (1 - a) + kpts[np.minimum(i0 + 1, len(kpts) - 1)] * a
    camera = ts.random_camera(rng, kpts[:, 11:13, :2].mean((0, 1)))
    xy, mask = ts.project(win, camera)
    if rng.random() < tl.OCC_PROB:
        mask = tl.occlude(rng, mask, win, camera)
    xy = ts.add_noise(rng, xy, mask)
    pts = [tl.target_3d(p, camera) for p in win]
    joints, hip = np.stack([p[0] for p in pts]), np.array([p[1] for p in pts])
    if augment:
        mask = drop(rng, mask)
        if rng.random() < 0.5:
            xy, mask, joints = flip(xy, mask, joints)
    return seq_features(xy, mask), np.concatenate([joints.reshape(T, -1), hip[:, None]], -1).astype(np.float32)


def drop(rng, mask):
    """관절 누락: 흩어진 누락 + 가끔 사람 전체를 몇 프레임 놓침."""
    mask = mask & (rng.random(mask.shape) >= rng.uniform(*ts.DROP))
    if rng.random() < ts.BURST_PROB:
        a = rng.integers(T)
        mask[a:a + rng.integers(1, 9)] = False
    return mask


def flip(xy, mask, joints):
    xy = xy.copy()
    xy[..., 0] = ts.IMG_W - xy[..., 0]
    return xy[:, ts.FLIP_IDX], mask[:, ts.FLIP_IDX], joints[:, ts.FLIP_IDX] * [-1, 1, 1]


def make_set(clips, names, n, seed, augment):
    rng = np.random.default_rng(seed)
    X, Y = np.zeros((n, T, 85), np.float32), np.zeros((n, T, 52), np.float32)
    for i in range(n):
        X[i], Y[i] = make_sample(rng, clips, names, augment)
        if (i + 1) % 20000 == 0:
            print(f"[seq3d] 표본 {i + 1}/{n}", flush=True)
    return torch.from_numpy(X), torch.from_numpy(Y)


def loss_fn(pred, y, weight):
    return (pred - y).abs().mean() + weight * (pred.diff(dim=1) - y.diff(dim=1)).abs().mean()


def train(X, Y, weight, epochs, device, batch=256):
    torch.manual_seed(0)
    model = SeqLifter().to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)
    for _ in range(epochs):
        model.train()
        perm = torch.randperm(len(X))
        for i in range(0, len(X), batch):
            idx = perm[i:i + batch]
            loss = loss_fn(model(X[idx].to(device)), Y[idx].to(device), weight)
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        sched.step()
    return model.eval()


def report(name, model, X, Y, device):
    """가운데 프레임의 위치 오차, 움직임 오차, 움직임 크기(정답 = 100%). 가만히 있다고 답하면 크기가 0%가 된다."""
    with torch.no_grad():
        pred = torch.cat([model(X[i:i + 512].to(device)).cpu() for i in range(0, len(X), 512)])
    pj, yj = split_output(pred)[0][:, MID:MID + 2], split_output(Y)[0][:, MID:MID + 2]
    pv, yv = pj[:, 1] - pj[:, 0], yj[:, 1] - yj[:, 0]
    print(f"[seq3d] {name:<10} 위치 오차 {100 * (pj - yj).norm(dim=-1).mean():.2f}cm | 움직임 오차 {100 * (pv - yv).norm(dim=-1).mean():.3f} "
          f"(가만히 있을 때 {100 * yv.norm(dim=-1).mean():.3f})cm/프레임 | 움직임 크기 {100 * pv.norm(dim=-1).mean() / yv.norm(dim=-1).mean():.0f}%", flush=True)


# ---------- 실제 영상 ----------
def predict_seq(model, xy, mask, fps, device):
    """영상 fps에서 프레임마다 앞뒤 0.45초를 30fps로 맞춰 넣고 가운데 자세를 꺼낸다."""
    n, x = len(xy), []
    for i in range(n):
        t = np.clip(i + (np.arange(T) - MID) * fps / TARGET_FPS, 0, n - 1)
        i0 = np.floor(t).astype(int)
        i1 = np.minimum(i0 + 1, n - 1)
        a = (t - i0)[:, None, None]
        x.append(seq_features(xy[i0] * (1 - a) + xy[i1] * a, mask[i0] & mask[i1]))
    with torch.no_grad():
        joints, hip = split_output(model(torch.from_numpy(np.stack(x)).to(device))[:, MID].cpu())
    return joints.numpy(), hip.numpy()


def centered_mean(v, k=3, sigma=1.5):
    """앱이 하는 앞뒤 3프레임 가우시안 평균."""
    w = np.exp(-0.5 * (np.arange(-k, k + 1) / sigma) ** 2)
    pad = np.pad(v, [(k, k)] + [(0, 0)] * (v.ndim - 1), mode="edge")
    return sum(wi * pad[i:i + len(v)] for i, wi in enumerate(w / w.sum()))


def now(model, device, smooth):
    def run(xy, mask, fps):
        joints, hip = real.predict(model, xy, mask, device)
        pad = len(xy) - len(joints)
        joints, hip = np.concatenate([joints[:1].repeat(pad, 0), joints]), np.concatenate([hip[:1].repeat(pad), hip])
        return (centered_mean(joints), centered_mean(hip)) if smooth else (joints, hip)
    return run


def measure(run):
    """걷기: 관절·다리 가속도, 정강이 길이 변화, 두 발 사이 최대 거리 / 낙상: 골반이 내려간 시각, 가장 낮은 골반."""
    acc, legs, shin, stride, drops, low = [], [], [], [], {}, []
    for f in base.videos():
        if f.name != "Walk" and not f.name.startswith("Fall"):
            continue
        segs, fps = real.tracks(f)
        for k, (xy, mask) in enumerate(segs):
            joints, hip = run(xy, mask, fps)
            if f.name == "Walk":
                a = real.accel(joints[8:], fps)
                acc.append(a.ravel())
                legs.append(a[:, 13:17].ravel())
                bone = np.linalg.norm(joints[8:, 13:15] - joints[8:, 15:17], axis=-1)
                shin.append((bone.std(0) / bone.mean(0)).mean())
                stride.append(np.percentile(np.linalg.norm(joints[8:, 15] - joints[8:, 16], axis=-1), 90))
            else:
                drops[(str(f), k)] = real.drop_time(hip, fps)
                low.append(hip.min())
    return {"acc": np.median(np.concatenate(acc)), "legs": np.median(np.concatenate(legs)), "shin": 100 * np.mean(shin),
            "stride": np.mean(stride), "drops": drops, "low": np.median(low)}


def compare(runs):
    print("[real] 모델             관절 가속도  다리 가속도  정강이 변화  보폭(90%)  낙상 최저 골반  낙상 지연")
    ref = None
    for name, run in runs.items():
        m = measure(run)
        ref = ref or m
        late = np.array([m["drops"][k] - ref["drops"][k] for k in ref["drops"]])
        late = late[np.isfinite(late)]
        print(f"[real] {name:<16} {m['acc']:6.1f} m/s² {m['legs']:8.1f} m/s² {m['shin']:8.1f}% {m['stride']:9.2f}m {m['low']:10.2f}m "
              f"{1000 * np.median(late) if len(late) else 0:+8.0f}ms ({len(late)}개)", flush=True)


def main(a):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    tl.OCC_PROB = a.occ
    clips = ts.load_clips()
    val = ts.split_clips(sorted(clips))
    names = [n for n in sorted(clips) if n not in val]
    X, Y = make_set(clips, names, a.n, 0, True)
    Xv, Yv = make_set(clips, sorted(val), a.n_val, 1, False)
    old = load_lifter(tl.OUT / "lift_walk" / "best.pt", device)
    runs = {"lift_walk": now(old, device, False), "lift_walk+앞뒤평균": now(old, device, True)}
    for w in a.weights:
        name = f"seq_vel{w:g}"
        model = train(X, Y, w, a.epochs, device)
        report(name, model, Xv, Yv, device)
        (tl.OUT / name).mkdir(parents=True, exist_ok=True)
        torch.save({"model": model.state_dict(), "t": T}, tl.OUT / name / "best.pt")
        runs[name] = lambda xy, mask, fps, m=model: predict_seq(m, xy, mask, fps, device)
    compare(runs)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--weights", type=float, nargs="+", default=[0, 3], help="속도 오차의 비중")
    p.add_argument("--occ", type=float, default=0.8)
    p.add_argument("--n", type=int, default=100000)
    p.add_argument("--n-val", type=int, default=5000)
    p.add_argument("--epochs", type=int, default=30)
    main(p.parse_args())
