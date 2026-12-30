"""못 일어나는 사람 경보를 두 단계로 나누기 (RESULTS 51). 저장한 관절만 쓴다 (모두 개발용).
10초째 낮은 자세일 때: 누운 근거가 있으면 🚨 긴급, 없으면 🟠 확인 필요. 어느 쪽이든 알림은 울린다.
사용: python scripts/diagnose_down.py          등급 기준 비교
      python scripts/diagnose_down.py --ref    서 있는 키를 재는 방법 비교 (RESULTS 52)"""
import contextlib
import io
import sys
from collections import Counter

import numpy as np
import torch

import classify_misses as cm
import compare_cut as cc
import compare_real as cr
import replay_down as rd
from fallguard.down import MODE, RULE, VERY_LOW, new_down, posture, stand_height, step_down, torso_upright

SHARE, GRU_SEC = 0.2, 0.5      # 낮아진 동안 기울거나 아주 낮은 프레임의 비율 / GRU가 정상이 아니라고 본 시간


def watch(frames, fps, rule=RULE, mode=MODE):
    """긴급이 울린 때의 {기울기 비율, 아주 낮음 비율}. 울리지 않으면 None."""
    d, tilt, flat, low = new_down(), 0, 0, 0
    for k, f in enumerate(frames):
        state = posture(d, *f, k / fps, rule) if f else None
        if state == "low":
            ref = stand_height(d, k / fps, rule)
            low, tilt = low + 1, tilt + (torso_upright(*f) is False)
            flat += ref is not None and np.ptp(f[0][f[1], 1]) <= VERY_LOW * ref
        if step_down(d, state, 1 / fps, mode) in ("check", "urgent"):
            return {"tilt": tilt / max(low, 1), "flat": flat / max(low, 1)}
        if d["low"] == 0:
            tilt = flat = low = 0
    return None


def gru_seconds(path, model, device):
    """GRU가 정상이 아니라고 본 시간(초)"""
    use = [f for f in cr.collect(path) if f is not None]
    return float((cr.predict(model, use, device).argmax(1) != 0).sum() / float(np.load(path)["fps"])) if use else 0.0


def levels(hit, path, model, device):
    """기준별로 🚨인지: 모두(지금) / 자세 / 자세 또는 GRU"""
    shape = hit["tilt"] >= SHARE or hit["flat"] >= SHARE
    return {"지금": True, "자세": shape, "자세+GRU": shape or gru_seconds(path, model, device) >= GRU_SEC}


def why_missed(log, n, fps):
    """끝까지 긴급이 안 울린 낙상의 마지막 1초: 키 비율과 몸통"""
    d = new_down()
    for k in range(n):
        if k in log:
            state = posture(d, *log[k], k / fps, RULE)
            step_down(d, state, 1 / fps)
    tail = [log[k] for k in range(n - round(fps), n) if k in log]
    if len(tail) < fps / 2:
        return "거의 안 보임"
    ref = stand_height(d, n / fps)
    ratio = np.median([np.ptp(xy[m, 1]) for xy, m in tail if m.any()]) / ref if ref else np.nan
    size = "기준 키 없음" if not ref else "키 70% 이하" if ratio <= 0.7 else "키 70~85%" if ratio <= 0.85 else "키 85% 넘음"
    return f"{size}, 몸통 {'서 있음' if np.mean([torso_upright(*f) is not False for f in tail]) > 0.5 else '기울어짐'}"


def show(name, total, hits, minutes=None):
    text = " | ".join(f"{k} 🚨 {sum(h[k] for h in hits)}" + (f" ({100 * sum(h[k] for h in hits) / total:.1f}%)" if minutes is None else "") for k in ("지금", "자세", "자세+GRU"))
    print(f"{name}: {'영상 ' + str(total) + '개' if minutes is None else f'{minutes:.1f}분'} | {text}", flush=True)


def compare_ref():
    """A·H (F·G는 탈락): 누운 낙상의 🚨·🟠·없음, 일상(12초 이상, 그대로)의 🚨·🟠"""
    with contextlib.redirect_stdout(io.StringIO()):
        falls = [p for tag, p in rd.fall_items("cuda" if torch.cuda.is_available() else "cpu") if tag == "낙상 | 누운 채 끝남"]
    daily = [p for _, p in rd.daily_items()] + sorted((rd.DAILY_DIR / "gmdcsa").glob("*.npz"))
    table = {r: {"낙상": Counter(), "일상": Counter()} for r in "AH"}
    for kind, paths in (("낙상", falls), ("일상", daily)):
        for p in paths:
            log, fps, n = cm.track(p)
            if kind == "일상" and n / fps < 12:
                continue
            real, extra = rd.extended(log, n, fps)
            for r in table:
                hit = watch(real + (extra if kind == "낙상" else []), fps, r)
                table[r][kind]["없음" if hit is None else "🚨" if max(hit["tilt"], hit["flat"]) >= SHARE else "🟠"] += 1
    for r, t in table.items():
        print(r, "누운 채 끝난 낙상", dict(t["낙상"]), "| 일상", dict(t["일상"]))
    ok = [r for r in "H" if table[r]["낙상"]["없음"] < table["A"]["낙상"]["없음"] and table[r]["낙상"]["🚨"] >= table["A"]["낙상"]["🚨"]
          and table[r]["일상"]["🚨"] <= 1.1 * table["A"]["일상"]["🚨"] and table[r]["일상"]["🟠"] <= 1.5 * table["A"]["일상"]["🟠"]]
    print("[선택]", min(ok, key=lambda r: (table[r]["낙상"]["없음"], table[r]["일상"]["🚨"])) if ok else "A 유지")


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = cc.load("daily", device)
    with contextlib.redirect_stdout(io.StringIO()):
        falls = [p for tag, p in rd.fall_items(device) if tag == "낙상 | 누운 채 끝남"]
    hits, missed = [], Counter()
    for p in falls:
        log, fps, n = cm.track(p)
        real, extra = rd.extended(log, n, fps)
        hit = watch(real + extra, fps)
        if hit:
            hits.append(levels(hit, p, model, device))
        else:
            missed[why_missed(log, n, fps)] += 1
    show("누운 채 끝난 낙상 (15초 이어 붙임)", len(falls), hits)
    print("  긴급이 안 울린 것:", sum(missed.values()), dict(missed))
    groups, minutes = {}, Counter()
    for tag, p in rd.daily_items() + [("일상 | GMDCSA", p) for p in sorted((rd.DAILY_DIR / "gmdcsa").glob("*.npz"))]:
        log, fps, n = cm.track(p)
        if n / fps >= 12:
            minutes[tag] += n / fps / 60
            hit = watch([log.get(k) for k in range(n)], fps)
            groups.setdefault(tag, []).extend([levels(hit, p, model, device)] if hit else [])
    for tag in sorted(groups):
        show(tag, 0, groups[tag], minutes[tag])
    show("일상 합계", 0, [h for g in groups.values() for h in g], sum(minutes.values()))


if __name__ == "__main__":
    compare_ref() if "--ref" in sys.argv else main()
