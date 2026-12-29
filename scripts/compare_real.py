"""지금 모델(cmu)과 버전 2(real50) 비교 (RESULTS 45). 저장한 관절로 판단만 다시 돌린다. 모두 개발용 데이터.
AI 허브는 학습에 쓰지 않은 배우 8명의 영상(8방향 모두)만 쓴다. 화면에는 개수만 출력한다.
사용: python scripts/compare_real.py --new real50late"""
import argparse
import contextlib
import io

import numpy as np
import torch

import cache_aihub as ch
import compare_cut as cc
import eval_aihub as ah
import eval_final as ef
import fallguard.classify as classify
import fallguard.person as person
import replay_parts as rp
import train_real as tr
from sim3d.kpt_seq import features, resample

OFFICIAL = (168, 7, 6)                              # 최종 시험 2 결과 (RESULTS 43, 도구 검사용)
OTHERS = ("원본", "240", "URFD", "Le2i")


def aihub_items():
    info = tr.load_info()
    group = tr.split_actors(info)
    return [({**info[n], "set": "aihub", "group": "낙상" if info[n]["fall"] else "비낙상", "name": n}, ch.OUT / f"{n}.npz")
            for n in sorted(info) if group[n] == "compare" and (ch.OUT / f"{n}.npz").exists()]


def official_items():
    """최종 시험 2에서 쓴 284개."""
    info, labels = tr.load_info(), ah.load_labels()
    return [({**info[n], "set": "aihub", "group": "-", "name": n}, ch.OUT / f"{n}.npz") for n in ah.pick(labels)]


def quiet_replay(path):
    with contextlib.redirect_stdout(io.StringIO()):
        return rp.replay(path, None, None)


def collect(path):
    """한 영상에서 판단할 때마다 필요한 입력을 순서대로 모은다 (관절이 모자라면 None). 추적은 모델과 무관하다."""
    got = []

    def probe(model, buffer, fps, device):
        ok = classify.ready(buffer)
        got.append(features(*resample(*map(np.stack, zip(*buffer)), fps)) if ok else None)

    person.class_probs = probe
    quiet_replay(path)
    return got


def predict(model, feats, device, batch=4096):
    """모아 둔 입력을 한꺼번에 계산한다."""
    X = torch.from_numpy(np.stack(feats))
    with torch.no_grad():
        return torch.cat([model(X[i:i + batch].to(device)).cpu() for i in range(0, len(X), batch)]).numpy()


def score_fast(items, models, device):
    """영상마다 입력은 한 번만 모으고, 모델마다 확률을 넣어 경보를 다시 낸다."""
    out = {n: {} for n in models}
    for k, (item, path) in enumerate(items, 1):
        got = collect(path)
        use = [f for f in got if f is not None]
        for n, model in models.items():
            probs = iter(predict(model, use, device)) if use else iter(())
            order = iter([None if f is None else next(probs) for f in got])
            person.class_probs = lambda *_: next(order)
            out[n][item["name"]] = (item["fall"], ef.outcome({**item, "alarms": quiet_replay(path)}))
        if k % 200 == 0:
            print(f"[real] AI 허브 {k}/{len(items)}", flush=True)
    return out


def verdict(table, sizes, name):
    """미리 정한 기준: AI 허브에서 분명히 좋아지고, 다른 네 데이터에서 나빠지지 않았는지."""
    now, new, bad = table["cmu"], table[name], []
    fall, adl = sizes
    gain = 100 * (new["AI허브"][0] - now["AI허브"][0]) / fall
    fa_now, fa_new = 100 * now["AI허브"][1] / adl, 100 * new["AI허브"][1] / adl
    if gain < 5:
        bad.append(f"AI 허브 낙상 {gain:+.1f}%p (기준 +5 이상)")
    if fa_new > max(fa_now, 10):
        bad.append(f"AI 허브 비낙상 🔴 {fa_new:.1f}% (기준 {max(fa_now, 10):.1f} 이하)")
    for d in OTHERS:
        if new[d][0] < now[d][0] - 1:
            bad.append(f"{d} 낙상 감소")
        if new[d][1] > now[d][1] + 1:
            bad.append(f"{d} 오경보 증가")
    total = lambda t, k: sum(t[d][k] for d in OTHERS)
    if total(new, 0) < total(now, 0):
        bad.append(f"네 데이터 낙상 합계 {total(new, 0)} (기준 {total(now, 0)} 이상)")
    if total(new, 1) > total(now, 1):
        bad.append(f"네 데이터 일상 🔴 합계 {total(new, 1)} (기준 {total(now, 1)} 이하)")
    return "기준 통과" if not bad else "미달: " + ", ".join(bad)


def main(new):
    names = ("cmu", new)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    models, table = {n: cc.load(n, device) for n in names}, {n: {} for n in names}
    same = rp.counts(score_fast(official_items(), {"cmu": models["cmu"]}, device)["cmu"])[:3]
    print(f"[real] 도구 검사: 최종 시험 2의 284개 → {same}", "(공식 결과와 일치)" if same == OFFICIAL else f"!! 공식 결과 {OFFICIAL}와 다름", flush=True)
    items = aihub_items()
    sizes = sum(i["fall"] for i, _ in items), sum(not i["fall"] for i, _ in items)
    for n, res in score_fast(items, models, device).items():
        red, fa, org, fall_org = table[n]["AI허브"] = rp.counts(res)
        print(f"[real] AI허브 {n:10s} 낙상 🔴 {red}/{sizes[0]} ({100 * red / sizes[0]:.0f}%) 🟠 {fall_org} | 비낙상 🔴 {fa}/{sizes[1]} ({100 * fa / sizes[1]:.0f}%) 🟠 {org}", flush=True)
    person.class_probs = rp.memo_probs
    for data, rows in rp.datasets().items():
        for n in names:
            rp.MEMO.clear()
            table[n][data] = rp.counts(rp.score(rows, models[n], device))
            note = "" if n != "cmu" else ("  (아는 결과와 일치)" if table[n][data][:3] == rp.KNOWN[data] else f"  !! 아는 결과 {rp.KNOWN[data]}와 다름")
            print(f"[real] {data:5s} {n:10s} 낙상 🔴 {table[n][data][0]} | 일상 🔴 {table[n][data][1]} 🟠 {table[n][data][2]}{note}", flush=True)
    print(f"[판정] {new}:", verdict(table, sizes, new))


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("--new", default="real50")
    main(a.parse_args().new)
