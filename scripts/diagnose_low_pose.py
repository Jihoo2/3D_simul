"""낮은 자세 진단: 학습 표본에 서 있는 장면과 낮은 장면이 얼마나 뽑히는지, 지금 모델이 합성 낮은 자세를 얼마나 틀리는지 잰다.
학습·판정은 바꾸지 않는다. 실행: PYTHONPATH=src:scripts python scripts/diagnose_low_pose.py"""
import numpy as np
import torch

import train_seq as ts
from fallguard.classify import WEIGHTS
from fallguard.model import FLOOR_CLASSES, load_model
from sim3d.kpt_seq import features

GROUPS = ("서 있음", "낮추는 중", "낮은 자세")
N = 2000


def source(name):
    if "walk" in name:
        return "CMU 걷기"
    return "CMU" if name.startswith("cmu") else ("GMDCSA 낙상" if "fall" in name else "GMDCSA 일상")


def normal_frames(clips):
    """정상 라벨 프레임을 (출처, 묶음)별로 모은다."""
    out = {}
    for name, (kpts, states) in clips.items():
        for f, g in enumerate(ts.frame_groups(kpts)):
            if states[f] == 0:
                out.setdefault((source(name), int(g)), []).append((name, f))
    return out


def show_share(frames):
    total = sum(map(len, frames.values()))
    print(f"\n[1] 학습에서 '정상'으로 뽑히는 장면 구성 (정상 프레임 {total}개)")
    for g, label in enumerate(GROUPS):
        n = sum(len(v) for (_, k), v in frames.items() if k == g)
        parts = ", ".join(f"{s} {len(v)}" for (s, k), v in sorted(frames.items()) if k == g)
        print(f"  {label:<6} {100 * n / total:5.1f}%   ({parts})")


def samples(rng, clips, items, augment):
    xs = []
    for i in rng.integers(len(items), size=N):
        name, end = items[i]
        kpts = clips[name][0]
        window = ts.window_kpts(kpts, end, rng.uniform(*ts.SPEED) if augment else 1.0)
        xy, mask = ts.project(window, ts.random_camera(rng, kpts[:, 11:13, :2].mean((0, 1))))
        if augment:
            xy, mask = ts.add_noise(rng, xy, mask), ts.drop_points(rng, mask)
        xs.append(features(xy, mask))
    return np.stack(xs)


def show_errors(model, clips, frames, device, title, augment):
    print(f"\n[2] 지금 모델의 판단: {title} (전부 '정상'이 정답, 묶음마다 {N}개)")
    print("  출처          묶음        클립  " + "  ".join(f"{c:>7}" for c in FLOOR_CLASSES))
    rng = np.random.default_rng(0)
    for (src, g), items in sorted(frames.items()):
        x = torch.from_numpy(samples(rng, clips, items, augment)).to(device)
        with torch.no_grad():
            pred = model(x).argmax(1).cpu().numpy()
        rates = "  ".join(f"{100 * (pred == k).mean():6.1f}%" for k in range(len(FLOOR_CLASSES)))
        print(f"  {src:<10} {GROUPS[g]:<8} {len({n for n, _ in items}):4d}  {rates}")


def show_recall(model, clips, device):
    """낙상 쪽이 나빠지지 않았는지: 넘어지는 중·쓰러짐·바닥 프레임의 판단 비율 (노이즈 포함)."""
    print(f"\n[3] 낙상·바닥 프레임의 판단 (검증 클립 + 노이즈)")
    rng = np.random.default_rng(0)
    for k, items in ts.class_index(clips).items():
        if k == 0:
            continue
        x = torch.from_numpy(samples(rng, clips, items, True)).to(device)
        with torch.no_grad():
            pred = model(x).argmax(1).cpu().numpy()
        print(f"  정답 {FLOOR_CLASSES[k]:<8} " + "  ".join(f"{c} {100 * (pred == n).mean():5.1f}%" for n, c in enumerate(FLOOR_CLASSES)))


def model_val_clips():
    """지금 모델이 학습할 때 빼 둔 검증 클립 (그 뒤에 추가된 클립과 섞이지 않게 가중치 파일에서 읽음)."""
    return set(torch.load(WEIGHTS.split(",")[0], map_location="cpu")["val_clips"])


def main():
    ts.USE_FLOOR = True
    device = "cuda" if torch.cuda.is_available() else "cpu"
    clips = ts.drop_extra_cmu(ts.load_clips())
    val_names = model_val_clips()
    train = {k: v for k, v in clips.items() if k not in val_names}
    val = {k: v for k, v in clips.items() if k in val_names}
    counts = {s: sum(source(n) == s for n in clips) for s in sorted(map(source, clips))}
    print(f"[diag] 출처별 클립 {counts}, 지금 다시 나누면 검증이 같은가: {ts.split_clips(clips) == val_names}")
    print(f"[diag] 클립 학습 {len(train)} / 검증 {len(val)}, 모델 {WEIGHTS.split('/')[-2]} 등 3개")
    show_share(normal_frames(train))
    model = load_model(WEIGHTS, device)
    show_errors(model, val, normal_frames(val), device, "학습에 안 쓴 검증 클립", False)
    show_errors(model, val, normal_frames(val), device, "검증 클립 + 관절 노이즈·누락", True)
    show_recall(model, val, device)


if __name__ == "__main__":
    main()
