import sys

import numpy as np
import torch

import eval_caucafall as base
import eval_caucafall_seq as seq
from sim3d import paths

WEIGHTS = paths.ROOT / "runs" / "seq" / "exp2_kptseq" / "best.pt"
RULES = [("fall 5연속 (기존)", (1, 2), 5)] + [(f"fallen {n}연속", (2,), n) for n in (5, 10, 15, 20, 30)]


def video_classes(model, folder, device):
    d = np.load(seq.cache_path(folder))
    found = d["conf"].sum(1) > 0
    cls = seq.classify(model, seq.windows(d["xy"], d["conf"] >= seq.KPT_CONF, seq.video_fps(folder)), device)
    return np.where(found, cls, 0)


def alarm(cls, classes, n):
    return base.run_start(np.isin(cls, classes), n)


def rule_result(videos, classes, n):
    falls = adls = 0
    delays = []
    for folder, gt, cls in videos:
        start = alarm(cls, classes, n)
        if folder.name.startswith("Fall"):
            falls += start is not None
            if start is not None:
                delays.append(start - int(np.argmax(gt == 1)))
        else:
            adls += start is not None
    return falls, adls, delays


def adl_detail(videos, classes, n):
    names = sorted({f.name for f, _, _ in videos if not f.name.startswith("Fall")})
    return ", ".join(f"{a} {sum(alarm(c, classes, n) is not None for f, _, c in videos if f.name == a)}"
                     for a in names)


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = seq.load_model(sys.argv[1] if len(sys.argv) > 1 else WEIGHTS, device)
    videos = [(f, np.array([base.gt_label(p) for p in base.frames(f)]), video_classes(model, f, device))
              for f in base.videos()]
    for name, classes, n in RULES:
        falls, adls, delays = rule_result(videos, classes, n)
        med = np.median(delays) if delays else float("nan")
        print(f"[rule] {name:18s} 낙상 검출 {falls}/50, 일상 오경보 {adls}/50, 지연 중앙값 {med:+.0f}프레임")
        print(f"[rule]   오경보 내역: {adl_detail(videos, classes, n)}")


if __name__ == "__main__":
    main()
