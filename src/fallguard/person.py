"""사람별 경보 상태: 추적 기록에 버퍼·확률·경보 필드를 덧붙이고, 프레임마다 갱신한다."""
from collections import deque

from fallguard.alarm import is_down, shown_state, update_event
from fallguard.classify import class_probs
from sim3d.kpt_seq import frames_needed
from sim3d.pose import KPT_CONF
from sim3d.track import base_person


def new_person(fps):
    return {**base_person(), "buffer": deque(maxlen=frames_needed(fps)), "probs": [], "raw": [],
            "shown": [], "run": 0, "fall_run": 0, "event": None}


def update_person(p, xy, conf, model, fps, device, decide_at, frame_no):
    p["buffer"].append((xy, conf >= KPT_CONF))
    p["last"] = frame_no
    probs = class_probs(model, p["buffer"], fps, device)
    if probs is None:
        p["shown"].append(None)
        return None
    p["probs"].append(probs)
    p["fall_run"] = p["fall_run"] + 1 if int(probs.argmax()) == 1 else 0
    p["run"] = p["run"] + 1 if is_down(probs, p["fall_run"], fps) else 0
    new = update_event(p["event"], p["run"], p["probs"], fps, decide_at)
    started = new if new and new != p["event"] else None
    p["event"] = new
    p["raw"].append(int(probs.argmax()))
    p["shown"].append(shown_state(p["raw"]))
    return started


def worst_event(people):
    events = {p["event"] for p in people.values()}
    return "fall" if "fall" in events else ("floor" if "floor" in events else None)
