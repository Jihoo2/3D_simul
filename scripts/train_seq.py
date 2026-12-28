import argparse
import json
import math

import numpy as np
import torch
import torch.nn as nn

from sim3d import paths
from fallguard.model import CLASSES, FLOOR_CLASSES, FallGRU
from sim3d.occlusion import visible
from sim3d.kpt_seq import FLIP_IDX, T, features

IMG_W, IMG_H = 960, 540
DIST, HEIGHT, HFOV = (2.5, 8.0), (1.0, 4.0), (45.0, 95.0)
TARGET_Z = (0.5, 1.0)
STEEP_HEIGHT, STEEP_DIST = (2.4, 3.2), (1.5, 4.0)   # 천장 모서리 CCTV: 좁은 방에서 가까이, 가파르게(약 20~60°) 내려다봄
STEEP_PROB = 0.0   # --steep: 이 비율만큼 천장 CCTV 카메라로 뽑음 (RESULTS 21)
JITTER = 0.4
CUT_PROB = 0.0   # --cut: 이 비율만큼 낮고 가까운 카메라로 뽑고 몸에 가려진 관절을 지움 (RESULTS 42)
CUT_HEIGHT, CUT_DIST, CUT_HFOV, CUT_DOWN = (0.5, 1.8), (1.6, 4.0), (50.0, 80.0), (-5.0, 25.0)   # 높이 m, 거리 m, 화각 도, 내려다보는 각도 도
CUT_JITTER, CUT_KEEP, CUT_MIN, CUT_TRY = 0.8, 0.15, 4, 10   # 좌우 치우침 m / 가려져도 검출기가 맞히는 비율 / 마지막 프레임 최소 관절 / 다시 뽑는 횟수
SPEED = (0.7, 1.4)
NOISE = (0.005, 0.03)
DROP = (0.0, 0.15)
BURST_PROB = 0.3
BANK_PATH = paths.ROOT / "runs" / "seq" / "kpt_noise.npz"   # 실측 저해상도 관절 노이즈 (measure_kpt_noise.py)
BANK_PROB = 0.5   # --bank일 때 실측 노이즈를 더할 샘플 비율
BANK = None
USE_BODY = False   # 체형 증강: 시드 3개 비교에서 효과 없음 (오경보 평균 1.3 → 3.0)
BODY_RANGE = {"torso": 0.10, "leg": 0.10, "arm": 0.10, "shoulder": 0.15, "hip": 0.15, "head": 0.10}
LIMBS = [[9, 10], [7, 8, 9, 10], [13, 14, 15, 16], [15, 16], [0, 1, 2, 3, 4]]
TRAIN_N, VAL_N = 20000, 4000
VAL_RATIO, SPLIT_SEED = 0.15, 0
OUT = paths.ROOT / "runs" / "seq"
# 가구(의자·침대)가 필요한 일상 동작: 가구 없이 리타게팅되어 바닥에 앉거나 누운 모습이 됨 → 학습 제외
FURNITURE_HIP = 0.30
USE_FLOOR = False   # --floor: 일상 동작의 바닥 프레임을 floor 클래스로 (2단계 경보)
BED_CLIPS = {"gmd_s2_adl_16", "gmd_s4_adl_08"}   # 원본 영상 확인 결과 침대 위 동작 → 계속 제외


LOW_PROB = 0.0   # --low: 정상 표본 중 이 비율만큼 일상 동작의 낮추는 중·낮은 자세에서 뽑음 (RESULTS 32)
LOW_HIP, DOWN_SPEED = 0.70, 0.25   # 골반이 이보다 낮으면 낮은 자세(m) / 이보다 빨리 내려가면 낮추는 중(m/s)
CMU_USED = set("""02_06 26_09 26_10 26_11 64_26 64_27 64_28 64_29 64_30 69_68 69_69 69_70 69_71 69_72 69_73 69_74 69_75
115_06 115_07 115_08 115_09 13_29 13_30 14_06 14_14 22_14 23_14 23_03 86_02 86_08 136_09 136_10 49_02 49_03 75_13 75_14
13_39 13_40 13_41 13_42 16_01 16_02 111_06 111_07 111_08 139_16 139_17 139_18""".split())   # 분류기용 48개 (DATA_SOURCES)


# ---------- 데이터 읽기·나누기 ----------
def furniture_adl(name, kpts):
    return "adl" in name and kpts[:, 11:13, 2].mean(1).min() < FURNITURE_HIP


def skip_clip(name, kpts):
    return name in BED_CLIPS if USE_FLOOR else furniture_adl(name, kpts)


def clip_states(name, states):
    return np.where(states > 0, 3, 0) if USE_FLOOR and "adl" in name else states


def load_clips():
    clips, skipped = {}, []
    for path in sorted(paths.OUTPUT_DIR.glob("*/kpts3d.npz")):
        d = np.load(path)
        kpts = d["kpts"].astype(np.float64)
        if skip_clip(path.parent.name, kpts):
            skipped.append(path.parent.name)
            continue
        clips[path.parent.name] = (kpts, clip_states(path.parent.name, d["states"].astype(int)))
    print(f"[seq] 제외 {len(skipped)}개: {skipped}")
    return clips


def drop_extra_cmu(clips):
    """3D 화면용으로 나중에 추가한 CMU 걷기 클립은 분류기 학습에서 뺀다."""
    return {k: v for k, v in clips.items() if not k.startswith("cmu_adl_") or k[8:] in CMU_USED}


def frame_groups(kpts):
    """프레임마다 0 서 있음 / 1 낮추는 중 / 2 낮은 자세 (골반 높이와 0.33초 동안의 하강 속도)."""
    hip = kpts[:, 11:13, 2].mean(1)
    before = hip[np.maximum(np.arange(len(hip)) - 10, 0)]
    down = (before - hip) * 3 > DOWN_SPEED
    return np.where(hip >= LOW_HIP, 0, np.where(down, 1, 2))


def low_index(clips):
    """일상 동작의 정상 프레임만 [낮추는 중, 낮은 자세]로 모은다. 낙상 클립은 넘어지기 직전이라 넣지 않는다."""
    low = {1: [], 2: []}
    for name, (kpts, states) in clips.items():
        if "adl" in name:
            for f, g in enumerate(frame_groups(kpts)):
                if g and states[f] == 0:
                    low[g].append((name, f))
    return [v for v in low.values() if v]


def split_clips(names):
    rng = np.random.default_rng(SPLIT_SEED)
    val = set()
    for kind in ("fall", "adl"):
        group = sorted(c for c in names if kind in c)
        rng.shuffle(group)
        val.update(group[:max(1, round(len(group) * VAL_RATIO))])
    return val


def class_index(clips):
    index = {k: [] for k in range(len(FLOOR_CLASSES))}
    for name, (_, states) in clips.items():
        for f, s in enumerate(states):
            index[s].append((name, f))
    return {k: v for k, v in index.items() if v}


# ---------- 가상 카메라 ----------
def look_at(pos, target):
    fwd = (target - pos) / np.linalg.norm(target - pos)
    right = np.cross(fwd, [0, 0, 1.0])
    right /= np.linalg.norm(right)
    return np.stack([right, np.cross(fwd, right), fwd])


def random_camera(rng, center):
    steep = rng.random() < STEEP_PROB
    az, dist = rng.uniform(0, 2 * math.pi), rng.uniform(*(STEEP_DIST if steep else DIST))
    pos = np.array([center[0] + math.sin(az) * dist, center[1] - math.cos(az) * dist,
                    rng.uniform(*(STEEP_HEIGHT if steep else HEIGHT))])
    target = np.array([*(center + rng.uniform(-JITTER, JITTER, 2)), rng.uniform(*TARGET_Z)])
    focal = IMG_W / (2 * math.tan(math.radians(rng.uniform(*HFOV)) / 2))
    return pos, look_at(pos, target), focal


def low_camera(rng, center):
    """책상·선반 높이의 가까운 카메라. 사람 가운데를 겨누지 않아 넘어지면 화면 밖으로 잘린다."""
    az, dist, height = rng.uniform(0, 2 * math.pi), rng.uniform(*CUT_DIST), rng.uniform(*CUT_HEIGHT)
    pos = np.array([center[0] + math.sin(az) * dist, center[1] - math.cos(az) * dist, height])
    aim_z = height - dist * math.tan(math.radians(rng.uniform(*CUT_DOWN)))
    target = np.array([*(center + rng.uniform(-CUT_JITTER, CUT_JITTER, 2)), aim_z])
    return pos, look_at(pos, target), IMG_W / (2 * math.tan(math.radians(rng.uniform(*CUT_HFOV)) / 2))


def cut_view(rng, window, center):
    """잘림 + 몸에 가려짐. 마지막 프레임에 관절이 CUT_MIN개는 보이는 카메라를 고른다. 못 찾으면 평소 카메라."""
    for _ in range(CUT_TRY):
        camera = low_camera(rng, center)
        xy, mask = project(window, camera)
        if mask[-1].sum() < CUT_MIN:
            continue
        mask = mask & (visible(window, camera[0]) | (rng.random(mask.shape) < CUT_KEEP))
        if mask[-1].sum() >= CUT_MIN:
            return xy, mask
    return project(window, random_camera(rng, center))


def project(pts, camera):
    pos, R, focal = camera
    pc = (pts - pos) @ R.T
    z = pc[..., 2:3]
    xy = focal * pc[..., :2] / np.maximum(z, 1e-6) + [IMG_W / 2, IMG_H / 2]
    inside = (xy[..., 0] >= 0) & (xy[..., 0] < IMG_W) & (xy[..., 1] >= 0) & (xy[..., 1] < IMG_H)
    return xy, inside & (z[..., 0] > 0.1)


# ---------- 체형 증강 (관절 사이 길이만 바꾸고 자세는 유지) ----------
def body_factors(rng):
    return {k: 1 + rng.uniform(-r, r) for k, r in BODY_RANGE.items()}


def scale_chain(out, src, parent, child, s):
    out[:, child] = out[:, parent] + s * (src[:, child] - src[:, parent])


def reshape_body(src, f):
    out = src.copy()
    hip_mid, sh_mid = src[:, 11:13].mean(1), src[:, 5:7].mean(1)
    new_sh_mid = hip_mid + f["torso"] * (sh_mid - hip_mid)
    for side in (0, 1):
        out[:, 11 + side] = hip_mid + f["hip"] * (src[:, 11 + side] - hip_mid)
        scale_chain(out, src, 11 + side, 13 + side, f["leg"])
        scale_chain(out, src, 13 + side, 15 + side, f["leg"])
        out[:, 5 + side] = new_sh_mid + f["shoulder"] * (src[:, 5 + side] - sh_mid)
        scale_chain(out, src, 5 + side, 7 + side, f["arm"])
        scale_chain(out, src, 7 + side, 9 + side, f["arm"])
    out[:, :5] = new_sh_mid[:, None] + f["head"] * (src[:, :5] - sh_mid[:, None])
    return out


def keep_floor(src, out):
    out = out.copy()
    out[..., 2] += (src[..., 2].min(1) - out[..., 2].min(1))[:, None]
    return out


def random_body(rng, window):
    return keep_floor(window, reshape_body(window, body_factors(rng)))


# ---------- 창 만들기 ----------
def window_kpts(kpts, end, speed):
    t = np.clip(end - speed * np.arange(T)[::-1], 0, len(kpts) - 1)
    i0 = np.floor(t).astype(int)
    i1 = np.minimum(i0 + 1, len(kpts) - 1)
    a = (t - i0)[:, None, None]
    return kpts[i0] * (1 - a) + kpts[i1] * a


def add_noise(rng, xy, mask):
    scale = np.nanmedian(np.linalg.norm(xy.max(1) - xy.min(1), axis=-1))
    return xy + rng.normal(0, rng.uniform(*NOISE) * scale, xy.shape)


def drop_points(rng, mask):
    mask = mask & (rng.random(mask.shape) >= rng.uniform(*DROP))
    if rng.random() < BURST_PROB:
        a = rng.integers(T)
        mask[a:a + rng.integers(5, T + 1), LIMBS[rng.integers(len(LIMBS))]] = False
    return mask


def load_bank():
    d = np.load(BANK_PATH)
    ok, starts = d["valid"], d["starts"]
    segs = [t for a, b in zip(starts[:-1], starts[1:]) for t in range(a, b - T + 1) if ok[t:t + T].all()]
    return {"err": d["err"], "drop": d["drop"], "miss": d["miss"], "segs": np.array(segs)}


def frame_heights(xy, mask, scale):
    hi = np.where(mask, xy[..., 1], -np.inf).max(1)
    lo = np.where(mask, xy[..., 1], np.inf).min(1)
    h = np.where(mask.any(1), hi - lo, scale)
    return np.maximum(h, 0.25 * scale)


def bank_noise(rng, xy, mask):
    t = BANK["segs"][rng.integers(len(BANK["segs"]))]
    err, drop, miss = BANK["err"][t:t + T], BANK["drop"][t:t + T], BANK["miss"][t:t + T]
    scale = np.nanmedian(np.linalg.norm(xy.max(1) - xy.min(1), axis=-1))
    xy = xy + err * frame_heights(xy, mask, scale)[:, None, None]
    mask = mask & ~drop
    mask[miss] = False
    return xy, mask


def flip(rng, xy, mask):
    if rng.random() < 0.5:
        xy = xy.copy()
        xy[..., 0] = IMG_W - xy[..., 0]
        return xy[:, FLIP_IDX], mask[:, FLIP_IDX]
    return xy, mask


def pick_frame(rng, index, k, low):
    """클래스 k의 프레임 하나. 정상이면 LOW_PROB 확률로 낮추는 중·낮은 자세에서 뽑는다."""
    items = index[k]
    if k == 0 and low and rng.random() < LOW_PROB:
        items = low[rng.integers(len(low))]
    return items[rng.integers(len(items))]


def make_sample(rng, clips, index, augment, low=()):
    k = list(index)[rng.integers(len(index))]
    name, end = pick_frame(rng, index, k, low)
    kpts, _ = clips[name]
    center = kpts[:, 11:13, :2].mean((0, 1))
    window = window_kpts(kpts, end, rng.uniform(*SPEED) if augment else 1.0)
    if augment and USE_BODY:
        window = random_body(rng, window)
    cut = augment and rng.random() < CUT_PROB
    xy, mask = cut_view(rng, window, center) if cut else project(window, random_camera(rng, center))
    if augment:
        xy, mask = add_noise(rng, xy, mask), drop_points(rng, mask)
        if BANK is not None and rng.random() < BANK_PROB:
            xy, mask = bank_noise(rng, xy, mask)
        xy, mask = flip(rng, xy, mask)
    return features(xy, mask), k


def make_set(clips, n, seed, augment):
    rng, index = np.random.default_rng(seed), class_index(clips)
    low = low_index(clips) if augment and LOW_PROB > 0 else ()
    pairs = [make_sample(rng, clips, index, augment, low) for _ in range(n)]
    return torch.from_numpy(np.stack([p[0] for p in pairs])), torch.tensor([p[1] for p in pairs])


# ---------- 학습·평가 ----------
def predict(model, X, device, batch=1024):
    model.eval()
    with torch.no_grad():
        return torch.cat([model(X[i:i + batch].to(device)).argmax(1).cpu() for i in range(0, len(X), batch)])


def scores(pred, y):
    recall = [float((pred[y == k] == k).float().mean()) for k in range(int(y.max()) + 1)]
    pf, yf = (pred == 1) | (pred == 2), (y == 1) | (y == 2)
    tp = int((pf & yf).sum())
    p, r = tp / max(int(pf.sum()), 1), tp / max(int(yf.sum()), 1)
    return recall, 2 * p * r / max(p + r, 1e-9)


def train_epoch(model, opt, X, y, device, batch=256):
    model.train()
    loss_fn, perm, total = nn.CrossEntropyLoss(), torch.randperm(len(X)), 0.0
    for i in range(0, len(X), batch):
        idx = perm[i:i + batch]
        loss = loss_fn(model(X[idx].to(device)), y[idx].to(device))
        opt.zero_grad()
        loss.backward()
        opt.step()
        total += loss.item() * len(idx)
    return total / len(X)


def main(args):
    global STEEP_PROB
    STEEP_PROB = args.steep
    global CUT_PROB
    CUT_PROB = args.cut
    global LOW_PROB
    LOW_PROB = args.low
    global BANK, BANK_PROB
    BANK_PROB = args.bank_prob
    BANK = load_bank() if args.bank else None
    if BANK is not None:
        print(f"[seq] 실측 노이즈 구간 {len(BANK['segs'])}개, 적용 비율 {BANK_PROB}")
    global USE_BODY
    USE_BODY = not args.no_body
    global USE_FLOOR
    USE_FLOOR = args.floor
    torch.manual_seed(args.seed)
    clips = drop_extra_cmu(load_clips())
    val_names = split_clips(clips)
    train = {k: v for k, v in clips.items() if k not in val_names}
    val = {k: v for k, v in clips.items() if k in val_names}
    print(f"[seq] 클립 학습 {len(train)} / 검증 {len(val)}")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    n_classes = len(FLOOR_CLASSES) if USE_FLOOR else len(CLASSES)
    model = FallGRU(classes=n_classes).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    Xv, yv = make_set(val, VAL_N, seed=999, augment=False)
    out = OUT / args.name
    out.mkdir(parents=True, exist_ok=True)
    best = -1.0
    for epoch in range(1, args.epochs + 1):
        X, y = make_set(train, TRAIN_N, seed=args.seed * 1000 + epoch, augment=True)
        loss = train_epoch(model, opt, X, y, device)
        recall, f1 = scores(predict(model, Xv, device), yv)
        mark = ""
        if f1 > best:
            best, mark = f1, " *"
            torch.save({"state": model.state_dict(), "val_clips": sorted(val_names), "classes": n_classes}, out / "best.pt")
        rec = " ".join(f"{n} {r:.2f}" for n, r in zip(FLOOR_CLASSES, recall))
        print(f"[seq] {epoch:2d} 손실 {loss:.3f} | 검증 재현율 {rec} | 쓰러짐 F1 {f1:.3f}{mark}", flush=True)
    (out / "summary.json").write_text(json.dumps({"best_fall_f1": best}, indent=1))
    print(f"[seq] 최고 쓰러짐 F1 {best:.3f} → {out / 'best.pt'}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--name", default="exp2_kptseq")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--no-body", action="store_true")
    parser.add_argument("--floor", action="store_true")
    parser.add_argument("--steep", type=float, default=0.0, help="천장 CCTV 카메라 비율 (0~1)")
    parser.add_argument("--low", type=float, default=0.0, help="정상 표본 중 낮은 자세 비율 (0~1)")
    parser.add_argument("--cut", type=float, default=0.0, help="낮은 카메라에 잘리고 가려진 표본 비율 (0~1)")
    parser.add_argument("--bank", action="store_true", help="실측 저해상도 관절 노이즈 증강 (runs/seq/kpt_noise.npz)")
    parser.add_argument("--bank-prob", type=float, default=BANK_PROB, help="실측 노이즈를 더할 샘플 비율")
    main(parser.parse_args())
