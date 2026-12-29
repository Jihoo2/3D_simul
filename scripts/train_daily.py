"""실제 일상 동작을 더한 학습 (RESULTS 47): 합성 50% + AI 허브 25% + 일상 동작 25%.
일상 동작은 Ursul·Indoor Action·GMDCSA-24의 실제 관절(cache_daily.py)이고 '낙상이 아님'만 가르친다. AI 허브 창과 정답은 RESULTS 46과 같다.
사용: python scripts/train_daily.py --prepare          일상 동작 창 만들기 (한 번)
      python scripts/train_daily.py --name daily_s1 --seed 1"""
import argparse
import contextlib
import io
from collections import Counter

import numpy as np
import torch

import cache_app as ca
import train_real as tr
import train_seq as ts
from fallguard.model import FLOOR_CLASSES, FallGRU

CACHE, WINDOWS = ca.CACHE / "daily", ts.OUT / "daily_windows"
SOURCES = ("ursul", "indoor", "gmdcsa")
PICK = {("ursul", "S01"), ("ursul", "S06"), ("ursul", "S15"), ("ursul", "S20"), ("indoor", "S3")}   # 회차 고르기에만 쓰는 사람
FLOOR = 3
AIHUB, DAILY = 0.25, 0.25


# ---------- 일상 동작 창 ----------
def describe(source, name, val_clips):
    """파일 이름 → (동작 묶음, 정답, 학습/고르기). 쓰지 않는 영상이면 None."""
    kind, who, rest = name.split("_", 2)
    group = "pick" if (source, who) in PICK else "train"
    if kind in ("Fall", "falling-down"):
        return None
    if source == "ursul":
        return rest[:3], tr.NOT_FALL, group
    if source == "indoor":
        return f"{kind}_{who}", FLOOR if kind == "lying-on-the-floor" else tr.NOT_FALL, group
    return None if f"gmd_{who.lower()}_adl_{rest}" in val_clips else (name, tr.NOT_FALL, group)


def windows_of(path):
    """앱과 같은 추적으로 가장 오래 보인 사람의 1초 창 (관절 9개 이상일 때만)."""
    with contextlib.redirect_stdout(io.StringIO()):
        _, log = tr.track_person(path)
    return [(w[0].astype(np.float32), w[1]) for _, _, w in log if w is not None]


def prepare():
    val_clips = ts.split_clips(ts.drop_extra_cmu(ts.load_clips()))
    rows = {"train": [], "pick": []}
    for source in SOURCES:
        used, empty = Counter(), 0
        for path in sorted((CACHE / source).glob("*.npz")):
            info = describe(source, path.stem, val_clips)
            if info is None:
                continue
            key, label, group = info
            found = windows_of(path)
            empty += not found
            used[group] += len(found)
            rows[group] += [(xy, mask, label, source, f"{source}_{key}") for xy, mask in found]
        print(f"[daily] {source}: 창 {dict(used)}, 관절이 모자라 빠진 영상 {empty}개", flush=True)
    WINDOWS.mkdir(parents=True, exist_ok=True)
    for group, r in rows.items():
        np.savez(WINDOWS / f"{group}.npz", **{k: np.array([v[i] for v in r]) for i, k in enumerate(("xy", "mask", "y", "source", "key"))})
        print(f"[daily] {group}: 창 {len(r)}개, 그중 바닥 {sum(v[2] == FLOOR for v in r)}개")


# ---------- 표본 뽑기 ----------
def daily_index(data):
    """{데이터: [동작 묶음마다 창 번호]} → 데이터, 동작 순서로 고르게 뽑기 위한 것"""
    return {s: [np.where(data["key"] == k)[0] for k in np.unique(data["key"][data["source"] == s])] for s in np.unique(data["source"])}


def daily_sample(rng, data, index, augment):
    groups = index[list(index)[rng.integers(len(index))]]
    rows = groups[rng.integers(len(groups))]
    j = rows[rng.integers(len(rows))]
    k = int(data["y"][j])
    return tr.real_sample(rng, data, {k: np.array([j])}, augment)


def daily_set(data, n, seed, augment):
    rng, index = np.random.default_rng(seed + 500_000), daily_index(data)
    pairs = [daily_sample(rng, data, index, augment) for _ in range(n)]
    return torch.from_numpy(np.stack([p[0] for p in pairs])), torch.tensor([p[1] for p in pairs])


def join(*sets):
    return torch.cat([s[0] for s in sets]), torch.cat([s[1] for s in sets])


# ---------- 학습 ----------
def load_windows():
    tr.LATE_FLOOR = True
    aihub = {g: dict(np.load(tr.windows_dir() / f"{g}.npz")) for g in ("train", "pick")}
    return aihub, {g: dict(np.load(WINDOWS / f"{g}.npz")) for g in ("train", "pick")}


def main(args):
    ts.USE_FLOOR = True
    torch.manual_seed(args.seed)
    clips = ts.drop_extra_cmu(ts.load_clips())
    val_names = ts.split_clips(clips)
    train = {k: v for k, v in clips.items() if k not in val_names}
    aihub, daily = load_windows()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    Xs, ys = ts.make_set({k: clips[k] for k in val_names}, ts.VAL_N, seed=999, augment=False)
    Xr, yr = join(tr.real_set(aihub["pick"], ts.VAL_N // 2, 999, False), daily_set(daily["pick"], ts.VAL_N // 2, 999, False))
    model = FallGRU(classes=len(FLOOR_CLASSES)).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    out, best = ts.OUT / args.name, -1.0
    out.mkdir(parents=True, exist_ok=True)
    n_hub, n_day = round(ts.TRAIN_N * AIHUB), round(ts.TRAIN_N * DAILY)
    for epoch in range(1, args.epochs + 1):
        seed = args.seed * 1000 + epoch
        X, y = join(ts.make_set(train, ts.TRAIN_N - n_hub - n_day, seed, True),
                    tr.real_set(aihub["train"], n_hub, seed, True), daily_set(daily["train"], n_day, seed, True))
        loss = tr.train_epoch(model, opt, X, y, device)
        f_syn, pred = tr.fall_f1(ts.predict(model, Xs, device), ys), ts.predict(model, Xr, device)
        f_real, half = tr.fall_f1(pred, yr), ts.VAL_N // 2
        wrong = float(((pred[half:] == 1) | (pred[half:] == 2)).sum()) / half
        score, mark = (f_syn + f_real) / 2, ""
        if score > best:
            best, mark = score, " *"
            torch.save({"state": model.state_dict(), "val_clips": sorted(val_names), "classes": len(FLOOR_CLASSES)}, out / "best.pt")
        print(f"[daily] {epoch:2d} 손실 {loss:.3f} | 넘어짐 F1 합성 {f_syn:.3f} 실제 {f_real:.3f} | 일상을 넘어짐으로 본 비율 {100 * wrong:.1f}%{mark}", flush=True)
    print(f"[daily] {args.name} 끝, 가장 좋은 평균 F1 {best:.3f}")


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("--prepare", action="store_true")
    a.add_argument("--name", default="daily_s1")
    a.add_argument("--seed", type=int, default=1)
    a.add_argument("--epochs", type=int, default=30)
    a = a.parse_args()
    prepare() if a.prepare else main(a)
