"""① 놓친 낙상 분류 (개발용 분석, 판정은 바꾸지 않음): 쓰러진 채 못 일어난 사고였는지, 일어났는지, 영상이 짧았는지.
확정 모델 daily로, 이미 시험이 끝난 데이터의 저장된 관절만 쓴다 (AI 허브는 학습에 안 쓴 배우 8명). 화면에는 개수만 출력한다.
사용: python scripts/classify_misses.py"""
import contextlib
import io
import json
from collections import Counter

import numpy as np
import torch

import cache_app as ca
import compare_cut as cc
import compare_real as cr
import eval_hare as hare
import fallguard.person as person
import replay_parts as rp
from fallguard.classify import MIN_VISIBLE
from sim3d.pose import KPT_CONF

KNOWN = {"URFD": 7, "Le2i": 86, "AI허브": 452, "HARE": 644}   # daily가 맞힌 낙상 수 (RESULTS 47·48, 도구 검사용)
LOW, SEE = 0.7, 5                                     # 누움: 서 있을 때 세로 길이의 70% 이하 / 보임: 관절 5개 이상
BINS = (2, 5, 10)                                     # 누운 채 남은 시간(초) 구간


def track(path):
    """가장 오래 추적된 사람의 {프레임: (관절, 보임)}, fps, 전체 프레임 수"""
    d = np.load(path)
    fps, people, logs = float(d["fps"]), {}, {}
    order = {i: np.where(d["frame"] == i)[0] for i in np.unique(d["frame"])}
    with contextlib.redirect_stdout(io.StringIO()):
        for i in range(int(d["n"])):
            rows = order.get(i, [])
            active = {int(d["pid"][r]) for r in rows}
            for r in rows:
                p = ca.get_person(people, int(d["pid"][r]), d["box"][r], i, fps, active, lambda: ca.new_person(fps))
                p["box"], p["last"] = d["box"][r], i
                logs.setdefault(id(p), (p, {}))[1][i] = (d["xy"][r], d["conf"][r] >= KPT_CONF)
            ca.forget_old(people, i, fps)
    return max((log for _, log in logs.values()), key=len, default={}), fps, int(d["n"])


def height(xy, mask):
    return float(np.ptp(xy[mask, 1])) if mask.sum() >= SEE else np.nan


def median(values):
    values = [v for v in values if np.isfinite(v)]
    return float(np.median(values)) if values else np.nan


def stand_height(h, start, fps):
    """넘어지기 전 1.5초의 세로 길이. 없으면 영상 전체에서 큰 쪽(95%)."""
    before = median([v for i, v in h.items() if start - 1.5 * fps <= i < start])
    seen = [v for v in h.values() if np.isfinite(v)]
    return before if np.isfinite(before) else float(np.percentile(seen, 95)) if seen else np.nan


def low_seconds(h, stand, n, fps):
    """영상 끝에서 거꾸로, 1초 넘게 높아지지 않고 누워 있던 시간."""
    first, high = n, 0
    for i in range(n - 1, -1, -1):
        v = h.get(i, np.nan)
        if np.isfinite(v):
            high = 0 if v <= LOW * stand else high + 1
            first = i if v <= LOW * stand else first
        if high > fps:
            break
    return (n - first) / fps


def movement(log, n, fps, stand):
    """마지막 2초 동안 1초 간격으로 관절이 움직인 거리 / 서 있을 때 키."""
    step, out = round(fps), []
    for i in range(max(step, n - 2 * step), n):
        if i in log and i - step in log:
            (a, ma), (b, mb) = log[i], log[i - step]
            both = ma & mb
            if both.sum() >= SEE:
                out.append(np.median(np.linalg.norm(a[both] - b[both], axis=1)) / stand)
    return median(out)


def describe(item, path):
    """끝 상태: 누운 채 끝남 / 일어남 / 낮아진 적 없음 / 끝에 안 보임"""
    log, fps, n = track(path)
    h = {i: height(*v) for i, v in log.items()}
    stand, last = stand_height(h, item["start"], fps), median([h.get(i, np.nan) for i in range(n - round(fps), n)])
    seen = np.mean([np.isfinite(h.get(i, np.nan)) for i in range(n - round(fps), n)])
    after = [v for i, v in h.items() if i >= item["start"] and np.isfinite(v)]
    ready = np.mean([i in log and log[i][1].sum() >= MIN_VISIBLE for i in range(n - round(fps), n)])
    row = {"after": (n - item["start"]) / fps, "low": 0.0, "move": np.nan, "ready": ready}
    if seen < 0.5 or not np.isfinite(stand):
        return {**row, "end": "끝에 안 보임"}
    if last <= LOW * stand:
        return {**row, "end": "누운 채 끝남", "low": low_seconds(h, stand, n, fps), "move": movement(log, n, fps, stand)}
    return {**row, "end": "일어남" if min(after, default=np.inf) <= LOW * stand else "낮아진 적 없음"}


def bin_name(sec):
    k = sum(sec >= b for b in BINS)
    return ("2초 미만", "2~5초", "5~10초", "10초 이상")[k]


def show(name, rows):
    miss = [r for r in rows if r["out"] != "red"]
    hit = len(rows) - len(miss)
    print(f"\n=== {name}: 낙상 {len(rows)}, 🔴 {hit}, 놓침 {len(miss)}", "(아는 결과와 일치)" if hit == KNOWN[name] else f"!! 아는 결과 {KNOWN[name]}와 다름")
    for end in ("누운 채 끝남", "일어남", "낮아진 적 없음", "끝에 안 보임"):
        part = [r for r in miss if r["end"] == end]
        print(f"  {end}: {len(part)} | 🟠 울림 {sum(r['out'] == 'orange' for r in part)}, 경보 없음 {sum(r['out'] in ('none', 'early') for r in part)}"
              f" | 마지막 1초에 관절 부족 {sum(r['ready'] < 0.5 for r in part)} | 영상 {median([r['after'] for r in part]):.1f}초")
    lying = [r for r in miss if r["end"] == "누운 채 끝남"]
    print("  누운 채 끝난 것의 누워 있던 시간:", dict(Counter(bin_name(r["low"]) for r in lying)))
    move = [r["move"] for r in rows if r["end"] == "누운 채 끝남" and np.isfinite(r["move"])]
    if move:
        print(f"  (② 기준용) 누운 채 끝난 낙상 {len(move)}개의 1초 움직임/키: 중앙 {np.median(move):.3f}, 75% {np.percentile(move, 75):.3f}, 90% {np.percentile(move, 90):.3f}")


def scored(items, model, device):
    """(영상, 관절 파일, daily의 결과) 목록"""
    falls = [({**i, "name": f"{i['group']}/{i['name']}"}, p) for i, p in items if i["fall"]]
    person.class_probs = rp.raw_probs          # 회전 재검출이 있으면 추적이 모델 결과에 따라 달라져 빠른 계산(score_fast)을 쓸 수 없음
    out = []
    for i, p in falls:
        with contextlib.redirect_stdout(io.StringIO()):
            alarms = rp.replay(p, model, device)
        out.append((i, p, cr.ef.outcome({**i, "alarms": alarms})))
    return out


def lying_view(path, low, model, device):
    """누워 있던 동안 GRU가 가장 많이 고른 종류. 판단이 없었으면 '판단 없음'."""
    got = cr.collect(path)
    use = [f for f in got[-max(1, round(low * float(np.load(path)["fps"]))):] if f is not None]
    if not use:
        return "판단 없음"
    return ("정상", "넘어지는 중", "쓰러짐", "바닥")[Counter(cr.predict(model, use, device).argmax(1).tolist()).most_common(1)[0][0]]


def show_long(rows, model, device):
    """2초 넘게 누운 채 끝난 낙상: 알림별 개수와, 아무 알림이 없었던 이유"""
    long = [r for r in rows if r["end"] == "누운 채 끝남" and r["low"] >= 2]
    print("  2초 넘게 누운 채 끝난 낙상:", len(long), dict(Counter({"red": "🔴", "orange": "🟠"}.get(r["out"], "없음") for r in long)))
    silent = [r for r in long if r["out"] in ("none", "early")]
    print("    알림 없음의 누운 시간:", dict(Counter(bin_name(r["low"]) for r in silent)),
          "| 그동안 GRU의 판단:", dict(Counter(lying_view(r["path"], r["low"], model, device) for r in silent)))


def hare_falls():
    """HARE는 이미 한 번 판정한 결과를 그대로 쓴다 (다시 판정하지 않음). 넘어지기 시작한 때가 없어 영상 전체 길이를 쓴다."""
    rows = [json.loads(line) for line in hare.RESULT.read_text().splitlines()]
    return [({"name": r["name"], "start": 0}, hare.OUT / f"{r['name']}.npz", r["daily"]) for r in rows if r["fall"]]


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, data = cc.load("daily", device), rp.datasets()
    print("영상 = 넘어지기 시작한 뒤 남은 길이의 중앙값 (HARE는 영상 전체 길이)")
    print("HARE에서 회전 재검출된 관절:", sum(int(np.load(p)["rescued"].sum()) for p in hare.OUT.glob("*.npz")), "(0이어야 HARE 판정에 영향 없음)")
    rows = [{**describe(i, p), "out": o, "path": p} for i, p, o in hare_falls()]
    show("HARE", rows)
    show_long(rows, model, device)
    for name, items in {"AI허브": cr.aihub_items(), "Le2i": data["Le2i"], "URFD": data["URFD"]}.items():
        rows = [{**describe(i, p), "out": o, "path": p} for i, p, o in scored(items, model, device)]
        show(name, rows)
        show_long(rows, model, device)


if __name__ == "__main__":
    main()
