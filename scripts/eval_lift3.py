"""변환기 비교: 기본 / 몸 가려짐 / 높은 카메라 시험셋 (train_lift와 같은 검증 클립·seed)
사용: PYTHONPATH=src python scripts/eval_lift3.py lift_walk lift_steep"""
import sys

import torch

import train_lift as tl
import train_seq as ts
from sim3d.lift import Lifter

N_VAL, SEED = 20000, 1          # train_lift 기본값 (--n-val 20000, seed 0 + 1)
SETS = (("기본", False, 0.0), ("몸 가려짐", True, 0.0), ("높은 카메라", False, 1.0))


def load(name, device):
    model = Lifter().to(device)
    model.load_state_dict(torch.load(tl.OUT / name / "best.pt", map_location=device)["model"])
    return model.eval()


def make_sets(clips, val):
    sets = {}
    for label, occ, steep in SETS:
        tl.EVAL_OCC, ts.STEEP_PROB = occ, steep
        sets[label] = tl.make_set(clips, val, N_VAL, SEED, False)
    return sets


def main(names):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    clips = ts.load_clips()
    allnames = sorted(clips)
    val = sorted(ts.split_clips(allnames))
    ts.STEEP_PROB = 0.0
    _, Ytr, _ = tl.make_set(clips, [n for n in allnames if n not in val], N_VAL, 0, True)   # 기준선(평균 자세)용
    sets = make_sets(clips, val)
    for name in names:
        model = load(name, device)
        for label, (X, Y, S) in sets.items():
            print(f"=== {name} · {label} ===")
            tl.report(model, X, Y, S, Ytr, device)


if __name__ == "__main__":
    main(sys.argv[1:])
