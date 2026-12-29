"""버전 2 학습 (RESULTS 45): 합성 표본과 AI 허브 실제 관절을 반씩 섞어 GRU를 학습한다.
실제 관절은 cache_aihub.py가 저장한 것(로컬 전용)을 앱과 같은 추적·1초 버퍼로 잘라 쓴다. 배우 24명을 학습 13 / 고르기 3 / 비교 8로 나눈다.
사용: python scripts/train_real.py --prepare            실제 관절 창 만들기 (한 번)
      python scripts/train_real.py --name real50_s1 --seed 1
      두 명령에 --late-floor: 넘어진 지 오래된 창(넘어지는 움직임이 안 담김)을 '바닥'으로 가르친다 (RESULTS 46)"""
import argparse
import contextlib
import io
import json
import zipfile
from collections import Counter
from pathlib import PurePosixPath

import numpy as np
import torch

import cache_app as ca
import eval_aihub as ah
import train_seq as ts
from fallguard.classify import MIN_VISIBLE
from fallguard.model import FLOOR_CLASSES, FallGRU
from sim3d.kpt_seq import FLIP_IDX, features, resample
from sim3d.pose import KPT_CONF

CACHE, WINDOWS = ca.CACHE / "aihub", ts.OUT / "aihub_windows"
SPLIT = {"train": 13, "pick": 3, "compare": 8}      # 배우 수: 학습 / 가장 좋은 회차 고르기 / 비교
PER_SEC = 6                                         # 1초에 창 몇 개를 남길지
NOT_FALL = 4                                        # 비낙상 영상: '정상 또는 바닥' (둘 중 무엇인지는 정답에 없음)
LOW = 0.7                                           # 넘어진 뒤로 볼 기준: 관절 세로 길이가 서 있을 때의 70% 이하
LATE_FLOOR = False                                  # --late-floor
FALLEN_END, FLOOR_FROM = 1.7, 2.2                   # 시작 뒤 1.7초까지 쓰러짐, 2.2초부터 바닥 (사이는 버림)
REAL = 0.5                                          # 학습 표본 중 실제 관절 비율


# ---------- 정답과 배우 나누기 ----------
def load_info():
    """{영상 이름: 낙상 여부, 시작 프레임, 배우}"""
    out = {}
    with zipfile.ZipFile(ah.LABELS) as z:
        for i in z.infolist():
            name = PurePosixPath(ah.real_name(i))
            if name.parts[0] == "영상" and name.suffix == ".json":
                d = json.loads(z.read(i).decode("utf-8-sig"))
                out[name.stem] = {"fall": d["scene_info"]["scene_IsFall"] == "낙상", "start": d["sensordata"]["fall_start_frame"],
                                  "actor": d["actor_info"]["actor_id"]}
    return out


def split_actors(info):
    """배우를 섞어 세 무리로 나눈다 (항상 같은 결과)."""
    actors = np.random.default_rng(0).permutation(sorted({v["actor"] for v in info.values()})).tolist()
    a, b = SPLIT["train"], SPLIT["train"] + SPLIT["pick"]
    group = {actor: "train" if k < a else "pick" if k < b else "compare" for k, actor in enumerate(actors)}
    return {name: group[v["actor"]] for name, v in info.items()}


# ---------- 실제 관절 창 ----------
def height_of(xy, mask):
    return float(np.ptp(xy[mask, 1])) if mask.sum() >= 3 else np.nan


def track_person(path):
    """앱과 같은 추적으로 가장 오래 보인 사람의 [(프레임, 세로 길이, 창 또는 None)]을 낸다."""
    d = np.load(path)
    fps, people, logs = float(d["fps"]), {}, {}
    order = {i: np.where(d["frame"] == i)[0] for i in np.unique(d["frame"])}
    step = max(1, round(fps / PER_SEC))
    for i in range(int(d["n"])):
        rows = order.get(i, [])
        active = {int(d["pid"][r]) for r in rows}
        for r in rows:
            p = ca.get_person(people, int(d["pid"][r]), d["box"][r], i, fps, active, lambda: ca.new_person(fps))
            xy, mask = d["xy"][r], d["conf"][r] >= KPT_CONF
            p["box"], p["last"] = d["box"][r], i
            p["buffer"].append((xy, mask))
            full = len(p["buffer"]) == p["buffer"].maxlen and mask.sum() >= MIN_VISIBLE
            window = resample(np.stack([b[0] for b in p["buffer"]]), np.stack([b[1] for b in p["buffer"]]), fps) if full and i % step == 0 else None
            logs.setdefault(id(p), (p, []))[1].append((i, height_of(xy, mask), window))
        ca.forget_old(people, i, fps)
    return fps, max((log for _, log in logs.values()), key=len, default=[])


def frame_label(sec, height, stand):
    """낙상 영상에서 넘어지기 시작한 때부터 sec초 지난 프레임의 종류. 애매하면 None."""
    if sec <= -0.2:
        return 0
    if 0.2 <= sec <= 0.7:
        return 1
    if not (sec >= 0.7 and height <= LOW * stand):
        return None
    if not LATE_FLOOR or sec <= FALLEN_END:
        return 2
    return 3 if sec >= FLOOR_FROM else None


def windows_dir():
    return WINDOWS.with_name(WINDOWS.name + "_late") if LATE_FLOOR else WINDOWS


def video_windows(path, info):
    fps, log = track_person(path)
    before = [h for i, h, _ in log if -1.5 * fps <= i + 1 - info["start"] < 0 and np.isfinite(h)]
    stand = np.median(before) if before else np.nan
    out = []
    for i, h, w in log:
        k = frame_label((i + 1 - info["start"]) / fps, h, stand) if info["fall"] else NOT_FALL
        if w is not None and k is not None:
            out.append((w[0].astype(np.float32), w[1], k))
    return out


def prepare():
    info = load_info()
    group = split_actors(info)
    print("[real] 배우별 나누기:", dict(Counter(group.values())), "영상")
    windows_dir().mkdir(parents=True, exist_ok=True)
    for g in ("train", "pick"):
        items = []
        names = [n for n in sorted(info) if group[n] == g and (CACHE / f"{n}.npz").exists()]
        for k, name in enumerate(names, 1):
            with contextlib.redirect_stdout(io.StringIO()):
                items += video_windows(CACHE / f"{name}.npz", info[name])
            if k % 300 == 0:
                print(f"[real] {g} {k}/{len(names)}", flush=True)
        y = np.array([w[2] for w in items])
        np.savez(windows_dir() / f"{g}.npz", xy=np.stack([w[0] for w in items]), mask=np.stack([w[1] for w in items]), y=y)
        print(f"[real] {g}: 영상 {len(names)}개 → 창 {len(y)}개", {n: int((y == k).sum()) for k, n in enumerate([*FLOOR_CLASSES, "비낙상"])})


# ---------- 섞어서 학습 ----------
def real_sample(rng, data, index, augment):
    k = list(index)[rng.integers(len(index))]
    j = index[k][rng.integers(len(index[k]))]
    xy, mask = data["xy"][j].astype(np.float64), data["mask"][j]
    if augment:
        xy = ts.add_noise(rng, xy, mask)
        mask = ts.drop_points(rng, mask)
        if rng.random() < 0.5:
            xy, mask = (xy * [-1, 1])[:, FLIP_IDX], mask[:, FLIP_IDX]
    return features(xy, mask), k


def real_set(data, n, seed, augment):
    rng, y = np.random.default_rng(seed), data["y"]
    index = {int(k): np.where(y == k)[0] for k in np.unique(y)}
    pairs = [real_sample(rng, data, index, augment) for _ in range(n)]
    return torch.from_numpy(np.stack([p[0] for p in pairs])), torch.tensor([p[1] for p in pairs])


def loss_fn(logits, y):
    """비낙상은 '정상'과 '바닥' 확률의 합을 정답으로 본다. 나머지는 보통의 교차 엔트로피."""
    logp = logits.log_softmax(1)
    either = torch.logsumexp(logp[:, [0, 3]], 1)
    single = logp.gather(1, y.clamp(max=3)[:, None])[:, 0]
    return -torch.where(y == NOT_FALL, either, single).mean()


def train_epoch(model, opt, X, y, device, batch=256):
    model.train()
    perm, total = torch.randperm(len(X)), 0.0
    for i in range(0, len(X), batch):
        idx = perm[i:i + batch]
        loss = loss_fn(model(X[idx].to(device)), y[idx].to(device))
        opt.zero_grad()
        loss.backward()
        opt.step()
        total += loss.item() * len(idx)
    return total / len(X)


def fall_f1(pred, y):
    """넘어짐(넘어지는 중·쓰러짐) 대 나머지의 F1."""
    pf, yf = (pred == 1) | (pred == 2), (y == 1) | (y == 2)
    tp = int((pf & yf).sum())
    p, r = tp / max(int(pf.sum()), 1), tp / max(int(yf.sum()), 1)
    return 2 * p * r / max(p + r, 1e-9)


def main(args):
    ts.USE_FLOOR = True
    torch.manual_seed(args.seed)
    clips = ts.drop_extra_cmu(ts.load_clips())
    val_names = ts.split_clips(clips)
    train = {k: v for k, v in clips.items() if k not in val_names}
    real = {g: dict(np.load(windows_dir() / f"{g}.npz")) for g in ("train", "pick")}
    device = "cuda" if torch.cuda.is_available() else "cpu"
    Xs, ys = ts.make_set({k: clips[k] for k in val_names}, ts.VAL_N, seed=999, augment=False)
    Xr, yr = real_set(real["pick"], ts.VAL_N, seed=999, augment=False)
    model = FallGRU(classes=len(FLOOR_CLASSES)).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    out, best, n_real = ts.OUT / args.name, -1.0, round(ts.TRAIN_N * REAL)
    out.mkdir(parents=True, exist_ok=True)
    for epoch in range(1, args.epochs + 1):
        seed = args.seed * 1000 + epoch
        a, b = ts.make_set(train, ts.TRAIN_N - n_real, seed, True), real_set(real["train"], n_real, seed, True)
        loss = train_epoch(model, opt, torch.cat([a[0], b[0]]), torch.cat([a[1], b[1]]), device)
        f_syn, f_real = fall_f1(ts.predict(model, Xs, device), ys), fall_f1(ts.predict(model, Xr, device), yr)
        score, mark = (f_syn + f_real) / 2, ""
        if score > best:
            best, mark = score, " *"
            torch.save({"state": model.state_dict(), "val_clips": sorted(val_names), "classes": len(FLOOR_CLASSES)}, out / "best.pt")
        print(f"[real] {epoch:2d} 손실 {loss:.3f} | 넘어짐 F1 합성 {f_syn:.3f} 실제 {f_real:.3f}{mark}", flush=True)
    print(f"[real] {args.name} 끝, 가장 좋은 평균 F1 {best:.3f}")


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("--prepare", action="store_true")
    a.add_argument("--name", default="real50_s1")
    a.add_argument("--late-floor", action="store_true")
    a.add_argument("--seed", type=int, default=1)
    a.add_argument("--epochs", type=int, default=30)
    a = a.parse_args()
    LATE_FLOOR = a.late_floor
    prepare() if a.prepare else main(a)
