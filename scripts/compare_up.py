"""서 있는 동안 시간을 세는 방법 비교 (RESULTS 53): old / S (P·Q는 탈락). 모두 개발용.
사용: python scripts/compare_up.py"""
import contextlib
import io
from collections import Counter

import torch

import classify_misses as cm
import count_silent as cs
import diagnose_down as dd
import replay_down as rd

MODES = ("old", "S")


def level(hit):
    return "없음" if hit is None else "🚨" if max(hit["tilt"], hit["flat"]) >= dd.SHARE else "🟠"


def main():
    with contextlib.redirect_stdout(io.StringIO()):
        items = cs.rows("cuda" if torch.cuda.is_available() else "cpu")
    lying, silent, urgent = Counter(), Counter(), Counter()
    total = 0
    for _, item, path, result in items:
        if cm.describe(item, path)["end"] != "누운 채 끝남":
            continue
        total += 1
        log, fps, n = cm.track(path)
        real, extra = rd.extended(log, n, fps)
        for m in MODES:
            lv = level(dd.watch(real + extra, fps, mode=m))
            lying[m, lv] += 1
            silent[m] += lv == "없음" and result in ("none", "early")
    daily = [(t, p) for t, p in rd.daily_items()] + [("일상 | GMDCSA", p) for p in sorted((rd.DAILY_DIR / "gmdcsa").glob("*.npz"))]
    by, minutes = Counter(), 0.0
    for tag, p in daily:
        log, fps, n = cm.track(p)
        if n / fps < 12:
            continue
        minutes += n / fps / 60
        for m in MODES:
            lv = level(dd.watch([log.get(k) for k in range(n)], fps, mode=m))
            urgent[m, lv] += 1
            by[tag, m] += lv == "🚨"
    for m in MODES:
        print(f"{m:3s} 누운 낙상 {total}: 🚨 {lying[m, '🚨']} 🟠 {lying[m, '🟠']} 없음 {lying[m, '없음']} | 앱 전체로 조용함 {silent[m]} | 일상 {minutes:.0f}분: 🚨 {urgent[m, '🚨']} 🟠 {urgent[m, '🟠']}")
    log, fps, n = cm.track(rd.DAILY_DIR / "gmdcsa" / "ADL_S2_08.npz")
    print("허리 숙이기 운동 영상:", {m: level(dd.watch([log.get(k) for k in range(n)], fps, mode=m)) for m in MODES})
    print("일상 🚨 자세히:", {t: [by[t, m] for m in MODES] for t in sorted({t for t, _ in by})})
    ok = [m for m in MODES if silent[m] <= silent["old"] and lying[m, "🚨"] >= 0.9 * total]
    print("[선택]", min(ok, key=lambda m: urgent[m, "🚨"]))


if __name__ == "__main__":
    main()
