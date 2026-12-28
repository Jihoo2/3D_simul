"""저장한 검출 결과(cache_app.py)로 판단만 다시 돌린다. 최종 채택은 반드시 eval_app으로 확인한다.
사용: SEQ=cmu KEEP_TIME=interp python scripts/replay_app.py 360_x4v3 [--list]"""
import argparse

import numpy as np
import torch

import eval_caucafall as base
from cache_app import CACHE
from eval_two_level import report, tally
from fallguard.alarm import PRE_SEC, POST_SEC, flush_alarm
from fallguard.classify import SEQ, WEIGHTS
from fallguard.model import load_model
from fallguard.person import KEEP_TIME, is_falling, new_person, update_person
from sim3d.pose import KPT_CONF
from sim3d.track import forget_old, get_person


def usable(people, pid, rescued):
    return not rescued or (pid in people and is_falling(people[pid]))


def note(p, i, rescued, conf):
    """진단 기록: 판단이 나온 프레임마다 (프레임 번호, 회전 재검출 여부, 보이는 관절 수)."""
    log = p.setdefault("log", [])
    if len(p["probs"]) > len(log):
        log.append((i, bool(rescued), int((conf >= KPT_CONF).sum())))


def describe(p, ev, fps):
    """경보 하나의 근거: 판정 구간의 실제 길이, 놓친 프레임, 회전 재검출 비율, 관절 수, 확률 합."""
    s = p["alarm"]["last"]["start"]
    seg = p["log"][max(0, s - round((PRE_SEC + 1) * fps)):s + round(POST_SEC * fps)]
    first, last = seg[0][0], seg[-1][0]
    return {"ev": ev, "frame": p["log"][min(s, len(p["log"]) - 1)][0], "miss": last - first + 1 - len(seg), "span": last - first + 1,
            "rot": sum(r[1] for r in seg) / len(seg), "vis": float(np.mean([r[2] for r in seg])),
            "scores": tuple(round(v, 1) for v in p["alarm"]["last"]["scores"])}


def replay(path, model, device):
    d = np.load(path)
    fps, people, alarms = float(d["fps"]), {}, []
    order = {i: np.where(d["frame"] == i)[0] for i in np.unique(d["frame"])}
    for i in range(int(d["n"])):
        rows = [r for r in order.get(i, []) if usable(people, int(d["pid"][r]), d["rescued"][r])]
        active = {int(d["pid"][r]) for r in rows}
        for r in rows:
            p = get_person(people, int(d["pid"][r]), d["box"][r], i, fps, active, lambda: new_person(fps))
            p["box"] = d["box"][r]
            ev = update_person(p, d["xy"][r], d["conf"][r], model, fps, device, None, i)
            note(p, i, d["rescued"][r], d["conf"][r])
            if ev:
                alarms.append(describe(p, ev, fps))
        forget_old(people, i, fps)
    for p in people.values():
        alarms += [describe(p, ev, fps) for ev in flush_alarm(p["alarm"], p["probs"], fps)]
    return alarms


def show(name, a):
    print(f"[red] {name:<28} 프레임 {a['frame']:4d} | 놓침 {a['miss']:3d}/{a['span']:3d} | 회전 {100 * a['rot']:3.0f}% | "
          f"관절 {a['vis']:4.1f} | 넘어짐·바닥 합 {a['scores']}")


def summary(label, items):
    if items:
        print(f"[red] {label} {len(items)}건 평균: 놓침 {100 * np.mean([a['miss'] / a['span'] for a in items]):.0f}%, "
              f"회전 {100 * np.mean([a['rot'] for a in items]):.0f}%, 관절 {np.mean([a['vis'] for a in items]):.1f}")


def main(name, listing):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, table, wrong, right = load_model(WEIGHTS, device), {}, [], []
    for folder in base.videos():
        alarms = replay(CACHE / name / f"{folder.parent.name}_{folder.name.replace(' ', '_')}.npz", model, device)
        tally(table, folder.name, {a["ev"] for a in alarms})
        red = [a for a in alarms if a["ev"] == "fall"][:1]
        if folder.name.startswith("Fall"):
            right += red
        else:
            wrong += red
            for a in red if listing else []:
                show(f"{folder.parent.name}/{folder.name}", a)
    print(f"\n[replay] {name}  SEQ={SEQ}  KEEP_TIME={KEEP_TIME}")
    report("replay", table)
    if listing:
        summary("일상 오경보", wrong)
        summary("진짜 낙상", right)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("name", help="runs/eval/app_cache 아래 폴더 이름 (예: 360_x4v3)")
    parser.add_argument("--list", action="store_true", help="일상 오경보를 영상별로 출력")
    a = parser.parse_args()
    main(a.name, a.list)
