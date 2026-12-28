"""부위 규칙·정보 부족 규칙 비교 (RESULTS 41): 저장한 검출 결과로 판단만 다시 돌린다.
데이터: CAUCAFall 원본·세로 240, URFD, Le2i (모두 개발용). GRU 결과는 재사용해 규칙만 바꿔 비교한다.
사용: python scripts/replay_parts.py"""
import contextlib
import io

import numpy as np
import torch

import cache_app as ca
import cache_final as cf
import eval_final as ef
import fallguard.parts as parts
import fallguard.person as person
from fallguard.alarm import flush_alarm
from replay_app import usable

RULES = {"지금": (False, False), "부위": (True, False), "부위+정보부족": (True, True)}
KNOWN = {"원본": (49, 2, 5), "240": (46, 1, 7), "URFD": (5, 5, 2), "Le2i": (83, 5, 3)}   # 이미 아는 결과 (도구 검사용)
MEMO, raw_probs = {}, person.class_probs


def memo_probs(model, buffer, fps, device):
    key = (fps, len(buffer), hash(b"".join(xy.tobytes() + m.tobytes() for xy, m in buffer)))
    if key not in MEMO:
        MEMO[key] = raw_probs(model, buffer, fps, device)
    return MEMO[key]


def datasets():
    dev = ef.dev_items()
    cauca = lambda name: [(i, ca.CACHE / name / (i["name"].replace("/", "_").replace(" ", "_") + ".npz")) for i in dev]
    return {"원본": cauca("orig_auto"), "240": cauca("240_auto"),
            "URFD": [(i, cf.cache_path(i)) for i in ef.urfd_items()], "Le2i": [(i, cf.cache_path(i)) for i in ef.le2i_items()]}


def replay(path, model, device):
    """앱과 같은 순서로 판단해 [경보 종류, 프레임] 목록을 낸다."""
    d = np.load(path)
    fps, n, people, alarms = float(d["fps"]), int(d["n"]), {}, []
    order = {i: np.where(d["frame"] == i)[0] for i in np.unique(d["frame"])}
    for i in range(n):
        rows = [r for r in order.get(i, []) if usable(people, int(d["pid"][r]), d["rescued"][r])]
        active = {int(d["pid"][r]) for r in rows}
        for r in rows:
            p = ca.get_person(people, int(d["pid"][r]), d["box"][r], i, fps, active, lambda: ca.new_person(fps))
            p["box"] = d["box"][r]
            ev = person.update_person(p, d["xy"][r], d["conf"][r], model, fps, device, None, i)
            if ev:
                alarms.append([ev, i + 1])
        alarms += [[ev, i + 1] for ev in person.tick_missing(people, active, fps)]
        ca.forget_old(people, i, fps)
    for p in people.values():
        alarms += [[ev, n] for ev in flush_alarm(p["alarm"], p["probs"], fps)]
    return alarms


def score(items, model, device):
    out = {}
    for item, path in items:
        with contextlib.redirect_stdout(io.StringIO()):
            out[f"{item['group']}/{item['name']}"] = (item["fall"], ef.outcome({**item, "alarms": replay(path, model, device)}))
    return out


def counts(res):
    n = lambda fall, kind: sum(f == fall and o == kind for f, o in res.values())
    return n(True, "red"), n(False, "red"), n(False, "orange"), n(True, "orange")


def changes(base, new):
    return [f"{k}: {base[k][1]}→{new[k][1]}" for k in base if base[k][1] != new[k][1]]


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, person.class_probs = ca.load_model(ca.WEIGHTS, device), memo_probs
    for name, items in datasets().items():
        MEMO.clear()
        base = None
        for rule, (parts.PART_RULE, parts.INFO_RULE) in RULES.items():
            res = score(items, model, device)
            red, fa, org, fall_org = counts(res)
            note = ""
            if base is None:
                base, note = res, "  (아는 결과와 일치)" if (red, fa, org) == KNOWN[name] else f"  !! 아는 결과 {KNOWN[name]}와 다름"
            total = sum(f for f, _ in res.values())
            print(f"[parts] {name:5s} {rule:8s} 낙상 🔴 {red}/{total} 🟠 {fall_org} | 일상 🔴 {fa}/{len(res) - total} 🟠 {org}{note}", flush=True)
            if res is not base:
                for fall, tag in ((True, "낙상"), (False, "일상")):
                    diff = changes({k: v for k, v in base.items() if v[0] == fall}, res)
                    print(f"           {tag} 바뀐 영상 {len(diff)}개: {diff}")


if __name__ == "__main__":
    main()
