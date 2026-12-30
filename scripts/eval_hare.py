"""최종 시험 3 (RESULTS 48): 처음 보는 HARE 데이터에서 cmu와 daily를 같은 관절로 한 번만 비교한다.
사용: python scripts/eval_hare.py --extract   관절 추출 (판정 없음, 끊기면 이어서 함)
      python scripts/eval_hare.py             판정 (딱 한 번. 결과 파일이 있으면 다시 돌지 않음)"""
import argparse
import csv
import hashlib
import json
import time
from collections import Counter, defaultdict

import cv2
import numpy as np
import torch

import cache_app as ca
import cache_final as cf
import compare_cut as cc
import compare_real as cr
import eval_aihub as ah
import eval_final as ef
import fallguard.person as person

DATA = ef.paths.DATASET_DIR / "hare"
OUT, RESULT = ca.CACHE / "hare", ef.OUT / "hare.jsonl"
NAMES = ("cmu", "daily")
LIMIT = {"WALK": 400, "NGU": 200}                     # 나머지(낙상·앉기·몸 낮추기)는 모두 씀
KOREAN = {"FALL": "낙상", "NGD": "몸 낮추기", "SIT": "앉기", "WALK": "걷기", "NGU": "일어나기"}
DAILY = ("NGD", "SIT", "WALK")                        # 오경보 기준에 쓰는 동작 (NGU는 누운 채 시작하므로 따로 보고)


# ---------- 영상 고르기 ----------
def read_table():
    with open(DATA / "hare_day_split.csv", encoding="utf-8-sig") as f:
        return sorted((r for r in csv.DictReader(f) if r["split"] != "excluded"), key=lambda r: r["rel_path"])


def choose(rows):
    """동작마다 LIMIT개까지 무작위로 뽑는다 (시드 0, 항상 같은 결과)."""
    rng, by = np.random.default_rng(0), defaultdict(list)
    for r in rows:
        by[r["rel_path"].split("/")[-2]].append(r)
    out = []
    for kind in sorted(by):
        keep = sorted(rng.permutation(len(by[kind]))[:LIMIT.get(kind, len(by[kind]))])
        out += [{"set": "HARE", "group": kind, "fall": kind == "FALL", "start": 0, "name": f"{kind}_{k:04d}",
                 "member": by[kind][k]["rel_path"], "who": by[kind][k]["participant"] or "미상-" + by[kind][k]["split"]} for k in keep]
    return out


def cache_path(item):
    return OUT / f"{item['name']}.npz"


# ---------- 관절 추출 ----------
def extract_one(item, model, device):
    with ah.Clip(DATA / "HARE_DAY.zip", item["member"]) as video:
        if not cv2.VideoCapture(video).read()[0]:
            return False
        ca.save(OUT / "part.npz", *cf.detect_video({"set": "HARE", "path": video}, model, device))
    (OUT / "part.npz").rename(cache_path(item))
    return True


def extract(items):
    OUT.mkdir(parents=True, exist_ok=True)
    device, t0, bad = "cuda" if torch.cuda.is_available() else "cpu", time.time(), 0
    model, todo = ca.load_model(ca.WEIGHTS, device), [i for i in items if not cache_path(i).exists()]
    ef.frames_of, ef.fps_of = lambda it: ef.avi_frames(it["path"]), lambda it: cv2.VideoCapture(it["path"]).get(cv2.CAP_PROP_FPS)
    for k, item in enumerate(todo, 1):
        bad += not extract_one(item, model, device)
        if k % 50 == 0 or k == len(todo):
            spent = (time.time() - t0) / 60
            print(f"[hare] {k}/{len(todo)}  {spent:.0f}분, 남은 시간 약 {spent / k * (len(todo) - k):.0f}분", flush=True)
    print(f"[hare] 추출 끝. 저장 {sum(cache_path(i).exists() for i in items)}/{len(items)}, 읽지 못한 영상 {bad}")


# ---------- 판정 ----------
def judge(item, models, device):
    """한 영상의 모델별 결과와 길이, 판단한 시간(초)."""
    path = cache_path(item)
    d = np.load(path)
    got = cr.collect(path)
    use = [f for f in got if f is not None]
    row = {k: item[k] for k in ("name", "group", "fall", "who")}
    row |= {"sec": float(d["n"] / d["fps"]), "judged": len(use) / float(d["fps"])}
    for n, model in models.items():
        probs = iter(cr.predict(model, use, device)) if use else iter(())
        order = iter([None if f is None else next(probs) for f in got])
        person.class_probs = lambda *_: next(order)
        row[n] = ef.outcome({**item, "alarms": cr.quiet_replay(path)})
    return row


def rate(rows, name, what="red"):
    return 100 * sum(r[name] == what for r in rows) / max(len(rows), 1)


def gain_interval(rows, times=10_000):
    """낙상 🔴 비율 차이(daily - cmu)의 95% 구간. 같은 사람의 영상은 묶어서 다시 뽑는다."""
    by = defaultdict(list)
    for r in rows:
        by[r["who"]].append((r["daily"] == "red") - (r["cmu"] == "red"))
    total, count = np.array([sum(v) for v in by.values()]), np.array([len(v) for v in by.values()])
    pick = np.random.default_rng(0).integers(len(total), size=(times, len(total)))
    return np.percentile(100 * total[pick].sum(1) / count[pick].sum(1), [2.5, 97.5])


def verdict(rows):
    falls, daily, low = ([r for r in rows if r["group"] in g] for g in (("FALL",), DAILY, ("NGD",)))
    diff = lambda part: rate(part, "daily") - rate(part, "cmu")
    lo, hi = gain_interval(falls)
    checks = {f"낙상 🔴 {diff(falls):+.1f}%p (기준 +3 이상, 95% 구간 {lo:+.1f}~{hi:+.1f}의 아래쪽이 0 초과)": diff(falls) >= 3 and lo > 0,
              f"걷기·앉기·몸 낮추기 🔴 {diff(daily):+.1f}%p (기준 +1 이하)": diff(daily) <= 1,
              f"몸 낮추기만 🔴 {diff(low):+.1f}%p (기준 +5 이하)": diff(low) <= 5}
    for text, ok in checks.items():
        print("[판정]", "통과" if ok else "미달", text)
    winner = "daily" if all(checks.values()) else "cmu"
    print(f"[판정] → {winner}{' 채택' if winner == 'daily' else ' 유지'}")
    print(f"[성능] {winner}: 낙상 🔴 {rate(falls, winner):.1f}% (목표 85 이상) | 일상 🔴 {rate(daily, winner):.1f}% (목표 10 이하)")


def report(rows):
    pct = lambda part, n, w="red": f"{sum(r[n] == w for r in part)}/{len(part)} ({rate(part, n, w):.1f}%)"
    for g in KOREAN:
        part = [r for r in rows if r["group"] == g]
        print(f"[HARE] {KOREAN[g]:6s}", " | ".join(f"{n} 🔴 {pct(part, n)} 🟠 {pct(part, n, 'orange')}" for n in NAMES))
    falls = [r for r in rows if r["fall"]]
    for tag, part in (("4초 미만", [r for r in falls if r["sec"] < 4]), ("4초 이상", [r for r in falls if r["sec"] >= 4])):
        print(f"[참고] 낙상 {tag}:", " | ".join(f"{n} {pct(part, n)}" for n in NAMES))
    for n in NAMES:
        miss = [r for r in falls if r[n] != "red"]
        print(f"[참고] {n}가 놓친 낙상 {len(miss)}: 🟠만 {sum(r[n] == 'orange' for r in miss)}, 판단한 시간이 1초 미만 {sum(r['judged'] < 1 for r in miss)}")
    verdict(rows)


def fingerprint():
    files = [ef.paths.ROOT / "runs" / "seq" / f"daily_s{s}" / "best.pt" for s in (1, 2, 3)]
    return ef.frozen() + " | daily " + " ".join(hashlib.sha256(f.read_bytes()).hexdigest()[:8] for f in files)


def test(items):
    if RESULT.exists():
        raise SystemExit(f"[hare] 멈춤 — 이미 한 번 시험함: {RESULT}")
    missing = sum(not cache_path(i).exists() for i in items)
    if missing > len(items) * 0.01:
        raise SystemExit(f"[hare] 멈춤 — 관절이 없는 영상 {missing}개. 먼저 --extract를 끝내세요")
    version, device = fingerprint(), "cuda" if torch.cuda.is_available() else "cpu"
    models, rows = {n: cc.load(n, device) for n in NAMES}, []
    for k, item in enumerate([i for i in items if cache_path(i).exists()], 1):
        rows.append(judge(item, models, device))
        if k % 200 == 0:
            print(f"[hare] 판정 {k}/{len(items)}", flush=True)
    RESULT.parent.mkdir(parents=True, exist_ok=True)
    RESULT.write_text("".join(json.dumps({**r, "version": version}, ensure_ascii=False) + "\n" for r in rows))
    print("[hare] 버전", version, "| 빠진 영상", missing)
    report(rows)


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("--extract", action="store_true")
    chosen = choose(read_table())
    print("[hare] 대상:", {KOREAN[k]: v for k, v in Counter(i["group"] for i in chosen).items()}, "| 사람", len({i["who"] for i in chosen}), flush=True)
    extract(chosen) if a.parse_args().extract else test(chosen)
