import numpy as np
import torch

import eval_caucafall as base
import eval_caucafall_seq as seq
from sim3d import paths

WEIGHTS = paths.ROOT / "runs" / "seq" / "exp2_kptseq" / "best.pt"
THRESHOLDS = (0.3, 0.0)


def video_classes(model, folder, thr, device):
    d = np.load(seq.cache_path(folder))
    found = d["conf"].sum(1) > 0
    mask = (d["conf"] >= thr) & found[:, None]
    cls = seq.classify(model, seq.windows(d["xy"], mask, seq.video_fps(folder)), device)[found]
    return np.bincount(cls, minlength=3), float(mask[found].mean())


def report(model, thr, device):
    counts, vis = {}, []
    for folder in base.videos():
        c, v = video_classes(model, folder, thr, device)
        counts[folder.name] = counts.get(folder.name, 0) + c
        vis.append(v)
    print(f"[diag] 보임 문턱 {thr}: 평균 보임 비율 {np.mean(vis):.2f}")
    for name, c in sorted(counts.items()):
        p = c / c.sum()
        print(f"[diag]   {name:16s} normal {p[0]:.2f} / falling {p[1]:.2f} / fallen {p[2]:.2f}")


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = seq.load_model(WEIGHTS, device)
    for thr in THRESHOLDS:
        report(model, thr, device)


if __name__ == "__main__":
    main()
