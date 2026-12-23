"""저장된 변환기들을 같은 검증셋 두 개(가려짐 없음 / 몸 가려짐)로 평가한다.
사용: PYTHONPATH=src python scripts/eval_lift.py lift_v1 lift_cmu lift_occ"""
import sys

import torch

import train_lift as tl
import train_seq as ts
from sim3d.lift import load_lifter

N_VAL, SEED = 20000, 1   # train_lift 기본값(seed 0 → 검증 seed 1)과 같게


def val_sets(clips, names):
    tl.EVAL_OCC = False
    clean = tl.make_set(clips, names, N_VAL, SEED, False)
    tl.EVAL_OCC = True
    occ = tl.make_set(clips, names, N_VAL, SEED, False)
    return clean, occ


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    clips = ts.load_clips()
    val_names = sorted(ts.split_clips(sorted(clips)))
    clean, occ = val_sets(clips, val_names)
    for name in sys.argv[1:]:
        model = load_lifter(tl.OUT / name / "best.pt", device)
        for tag, (X, Y, S) in (("가려짐 없음", clean), ("몸 가려짐", occ)):
            print(f"[eval] {name} — {tag}")
            tl.report(model, X, Y, S, Y, device)


if __name__ == "__main__":
    main()
