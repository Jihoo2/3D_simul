"""바닥 체류 규칙 비교 (RESULTS 50). 이미 시험이 끝난 데이터의 저장된 관절만 쓴다 (모두 개발용).
영상이 짧아 10초를 볼 수 없으므로, 마지막 1초를 앞뒤로 되풀이해 15초 이어 붙인 뒤 긴급이 울리는지 본다.
사용: python scripts/replay_down.py          후보 비교 (끝을 이어 붙임)
      python scripts/replay_down.py --long   고른 규칙이 실제 일상 영상에서 잘못 울리는 횟수 (이어 붙이지 않음, 12초 이상 영상만)"""
import contextlib
import io
import json
import sys
from collections import defaultdict

import numpy as np
import torch

import cache_app as ca
import classify_misses as cm
import compare_cut as cc
import compare_real as cr
import eval_hare as hare
import replay_parts as rp
from fallguard.down import RULE, RULES, new_down, posture, step_down

EXTRA = 15.0
DAILY_DIR = ca.CACHE / "daily"


def extended(log, n, fps):
    """프레임 순서대로 (관절, 보임) 또는 None. 끝에 마지막 1초를 앞뒤로 되풀이해 EXTRA초를 붙인다."""
    frames, last = [log.get(i) for i in range(n)], max(2, min(n, round(fps)))
    loop = frames[-last:][::-1] + frames[-last:]
    return frames, [loop[k % len(loop)] for k in range(round(EXTRA * fps))]


def run(log, n, fps, rule):
    """(원래 영상 안에서 확인 필요가 울렸는지, 이어 붙인 뒤 긴급이 울렸는지)"""
    d, sent = new_down(), []
    real, extra = extended(log, n, fps)
    for k, f in enumerate(real + extra):
        ev = step_down(d, posture(d, *f, k / fps, rule) if f else None, 1 / fps)
        if ev:
            sent.append((ev, k < n))
    return any(e != "up" and inside for e, inside in sent), any(e in ("check", "urgent") for e, _ in sent)


def measure(items):
    """[(이름표, 관절 파일)] → {이름표: {규칙: [(확인, 긴급), ...]}}"""
    out = defaultdict(lambda: {r: [] for r in RULES})
    for k, (tag, path) in enumerate(items, 1):
        log, fps, n = cm.track(path)
        for r in RULES:
            out[tag][r].append(run(log, n, fps, r) if n else (False, False))
        if k % 500 == 0:
            print(f"[down] {k}/{len(items)}", flush=True)
    return out


def fall_items(device):
    """낙상을 끝 상태와 daily의 결과로 나눈 이름표"""
    model, data = cc.load("daily", device), rp.datasets()
    rows = [("HARE", *x) for x in cm.hare_falls()]
    for name, items in {"AI허브": cr.aihub_items(), "Le2i": data["Le2i"], "URFD": data["URFD"]}.items():
        rows += [(name, *x) for x in cm.scored(items, model, device)]
    out = []
    for _, item, path, result in rows:
        end = cm.describe(item, path)
        long = end["end"] == "누운 채 끝남" and end["low"] >= 2
        out.append((f"낙상 | {end['end']}", path))
        if long and result in ("none", "early"):
            out.append(("낙상 | 2초 넘게 누웠는데 지금은 알림 없음", path))
    return out


def daily_items():
    """일상 동작 (HARE, CAUCAFall 원본, Indoor)"""
    rows = [json.loads(line) for line in hare.RESULT.read_text().splitlines()]
    out = [(f"일상 | HARE {hare.KOREAN[r['group']]}", hare.OUT / f"{r['name']}.npz") for r in rows if not r["fall"]]
    out += [("일상 | CAUCAFall", p) for i, p in rp.datasets()["원본"] if not i["fall"]]
    kinds = {"eating": "의자에서 먹기", "watching-tv": "TV 보기", "cleaning": "청소"}
    return out + [(f"일상 | Indoor {kinds[p.name.split('_')[0]]}", p) for p in sorted((DAILY_DIR / "indoor").glob("*.npz")) if p.name.split("_")[0] in kinds]


def choose(table):
    """선택 기준: 누운 채 끝난 낙상의 긴급이 A보다 1%p 넘게 줄지 않은 것 중 일상 긴급이 가장 적은 것 (일어나기 제외)."""
    lying = {r: 100 * np.mean([u for _, u in table["낙상 | 누운 채 끝남"][r]]) for r in RULES}
    daily = {r: sum(u for tag, v in table.items() if tag.startswith("일상") and "일어나기" not in tag for _, u in v[r]) for r in RULES}
    left = [r for r in RULES if lying[r] >= lying["A"] - 1]
    print("[선택]", {r: f"누운 낙상 {lying[r]:.1f}%, 일상 {daily[r]}" for r in RULES}, "→", min(left, key=daily.get))


def long_test():
    """일상 영상을 있는 그대로 흘려 긴급 횟수와 전체 시간을 센다."""
    items, total = daily_items() + [("일상 | GMDCSA", p) for p in sorted((DAILY_DIR / "gmdcsa").glob("*.npz"))], defaultdict(lambda: [0, 0.0, 0])
    for tag, path in items:
        log, fps, n = cm.track(path)
        if n / fps < 12:
            continue
        d, urgent = new_down(), 0
        for k in range(n):
            f = log.get(k)
            urgent += step_down(d, posture(d, *f, k / fps, RULE) if f else None, 1 / fps) in ("check", "urgent")
        for i, v in enumerate((1, n / fps / 60, urgent)):
            total[tag][i] += v
    for tag, (count, minutes, urgent) in sorted(total.items()):
        print(f"{tag}: 영상 {count}개, {minutes:.1f}분, 긴급 {urgent}번")


def main():
    with contextlib.redirect_stdout(io.StringIO()):
        falls = fall_items("cuda" if torch.cuda.is_available() else "cpu")
    table = measure(falls + daily_items())
    print("[down] 확인 = 원래 영상 안에서 🟠 이상, 긴급 = 끝을 15초 이어 붙였을 때 🚨")
    for tag in sorted(table):
        n = len(table[tag]["A"])
        cells = [f"{r}: 확인 {sum(c for c, _ in v)} ({100 * np.mean([c for c, _ in v]):.0f}%) 긴급 {sum(u for _, u in v)} ({100 * np.mean([u for _, u in v]):.0f}%)" for r, v in table[tag].items()]
        print(f"{tag} [{n}]  " + " | ".join(cells))
    choose(table)


if __name__ == "__main__":
    long_test() if "--long" in sys.argv else main()
