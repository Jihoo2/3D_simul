"""2단계 경보 평가: 바닥에 내려온 순간의 1.5초로 '낙상(🔴)'과 '바닥 체류(🟠)'를 가른다.
[two]    오프라인 규칙: 바닥 0.75초 이상인 구간마다 판정 (기존 공식 숫자)
[two-rt] 실시간 규칙: fallguard.alarm.replay_events — 데모·웹 앱과 같은 함수로 한 프레임씩 판정"""
import sys

import numpy as np
import torch

import eval_caucafall as base
import eval_caucafall_seq as seq
from fallguard.alarm import replay_events
from fallguard.model import Ensemble

DOWN = (2, 3)
PRE_SEC, POST_SEC = 0.5, 1.0   # 바닥 도착 0.5초 전 ~ 1초 후로 판정
ALPHA = 0.5                     # 낙상 근거가 floor 근거의 0.5배만 넘어도 낙상 (미검출 우선)
FALL_MAX_SEC = 0.0              # falling이 이보다 길면 바닥으로 본다 (0=끔, RESULTS 10)


def frame_probs(model, feats, device):
    with torch.no_grad():
        out = model(torch.from_numpy(feats).to(device))
        return (out if isinstance(model, Ensemble) else out.softmax(1)).cpu().numpy()


def runs(flags):
    start = None
    for i, f in enumerate(list(flags) + [False]):
        if f and start is None:
            start = i
        elif not f and start is not None:
            yield start, i
            start = None


def stuck_falling(cls, limit):
    out, n = np.zeros(len(cls), bool), 0
    for i, c in enumerate(cls):
        n = n + 1 if c == 1 else 0
        out[i] = limit > 0 and n > limit
    return out


def judge(p, start, fps):
    seg = p[max(0, start - round(PRE_SEC * fps)):start + round(POST_SEC * fps)]
    return "fall" if seg[:, 1].sum() + seg[:, 2].sum() >= ALPHA * seg[:, 3].sum() else "floor"


def video_probs(model, folder, device):
    d, fps = np.load(seq.cache_path(folder)), seq.video_fps(folder)
    p = frame_probs(model, seq.windows(d["xy"], d["conf"] >= seq.KPT_CONF, fps), device)
    p[d["conf"].sum(1) == 0] = np.eye(p.shape[1])[0]
    return p, fps


def offline_events(p, fps):
    cls = p.argmax(1)
    down = np.isin(cls, DOWN) | stuck_falling(cls, round(FALL_MAX_SEC * fps))
    return {judge(p, s, fps) for s, e in runs(down) if e - s >= seq.alarm_frames(fps)}


def realtime_events(p, fps):
    return set(replay_events(p, fps))


def tally(table, name, ev):
    row = table.setdefault(name, [0, 0, 0])
    row[0] += 1
    row[1] += "fall" in ev
    row[2] += "floor" in ev and "fall" not in ev


def report(tag, table):
    falls = sum(v[1] for k, v in table.items() if k.startswith("Fall"))
    fa = sum(v[1] for k, v in table.items() if not k.startswith("Fall"))
    floor_adl = sum(v[2] for k, v in table.items() if not k.startswith("Fall"))
    floor_fall = sum(v[2] for k, v in table.items() if k.startswith("Fall"))
    print(f"[{tag}] 낙상 → 🔴 {falls}/50 (🟠로만 잡힘 {floor_fall}), 일상 → 🔴 {fa}/50, 일상 → 🟠 {floor_adl}/50")
    for name, (n, red, orange) in sorted(table.items()):
        print(f"[{tag}]   {name:16s} 🔴 {red}/{n}  🟠 {orange}/{n}")


def main(weights):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = seq.load_model(weights, device)
    print(f"[two] falling 상한 {FALL_MAX_SEC}초 (0=규칙 끔)")
    off, rt = {}, {}
    for folder in base.videos():
        p, fps = video_probs(model, folder, device)
        tally(off, folder.name, offline_events(p, fps))
        tally(rt, folder.name, realtime_events(p, fps))
    report("two", off)
    report("two-rt", rt)


if __name__ == "__main__":
    if len(sys.argv) > 2:
        FALL_MAX_SEC = float(sys.argv[2])
    main(sys.argv[1])
