"""2단계 판정 방법 비교 (재학습 없음). 판정 구간·falling 포함·낙상 가중치를 바꿔 본다."""
import itertools
import sys

import numpy as np
import torch

import eval_caucafall as base
import eval_caucafall_seq as seq
from eval_two_level import DOWN, frame_probs, runs

PRE = (0.0, 0.5, 1.0)
POST = (1.0, 1.5)
ALPHA = (1.0, 0.7, 0.5)
USE_FALLING = (False, True)


def video_data(model, folder, device):
    d, fps = np.load(seq.cache_path(folder)), seq.video_fps(folder)
    p = frame_probs(model, seq.windows(d["xy"], d["conf"] >= seq.KPT_CONF, fps), device)
    p[d["conf"].sum(1) == 0] = np.eye(p.shape[1])[0]
    down = [(s, e) for s, e in runs(np.isin(p.argmax(1), DOWN)) if e - s >= seq.alarm_frames(fps)]
    return folder.name.startswith("Fall"), p, fps, down


def is_fall(p, fps, start, pre, post, alpha, use_falling):
    seg = p[max(0, start - round(pre * fps)):start + round(post * fps)]
    fall = seg[:, 2].sum() + (seg[:, 1].sum() if use_falling else 0)
    return fall >= alpha * seg[:, 3].sum()


def score(data, cfg):
    red_fall = red_adl = orange_adl = 0
    for fall_video, p, fps, down in data:
        kinds = {is_fall(p, fps, s, *cfg) for s, _ in down}
        red = True in kinds
        if fall_video:
            red_fall += red
        else:
            red_adl += red
            orange_adl += (not red) and (False in kinds)
    return red_fall, red_adl, orange_adl


def main(weights):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = seq.load_model(weights, device)
    data = [video_data(model, f, device) for f in base.videos()]
    results = [(score(data, cfg), cfg) for cfg in itertools.product(PRE, POST, ALPHA, USE_FALLING)]
    results.sort(key=lambda r: (-r[0][0], r[0][1], r[0][2]))
    for (rf, ra, oa), (pre, post, alpha, uf) in results[:12]:
        print(f"[grid] 직전 {pre}s 직후 {post}s α {alpha} falling {'O' if uf else 'X'} → "
              f"낙상 🔴 {rf}/50, 일상 🔴 {ra}/50, 일상 🟠 {oa}/50")
    base_cfg = next(r for r in results if r[1] == (0.0, 1.5, 1.0, False))
    print(f"[grid] (지금 설정) 직전 0s 직후 1.5s α 1.0 falling X → 낙상 🔴 {base_cfg[0][0]}/50, "
          f"일상 🔴 {base_cfg[0][1]}/50, 일상 🟠 {base_cfg[0][2]}/50")


if __name__ == "__main__":
    main(sys.argv[1])
