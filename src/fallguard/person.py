"""사람별 경보 상태: 추적 기록에 버퍼·확률·경보 필드를 덧붙이고, 프레임마다 갱신한다.
FILL_GAPS: 판단 보류·미검출 프레임도 시간 기록에 normal 한 줄을 넣어 평가와 같은 시간 흐름을 유지한다."""
import os
from collections import deque

import numpy as np

from fallguard.alarm import is_down, new_alarm, shown_state, step_alarm
from fallguard.classify import class_probs
from fallguard.parts import judge_parts, remember, step_info
from sim3d.kpt_seq import frames_needed
from sim3d.pose import KPT_CONF
from sim3d.track import base_person

NORMAL = np.eye(4)[0]
FILL_GAPS = os.environ.get("FILL_GAPS", "0") == "1"   # 기본 끔 (RESULTS 15: 켜면 악화)


KEEP_TIME = os.environ.get("KEEP_TIME", "0")   # 실험(RESULTS 33): 놓친 프레임의 시간 유지. 0 끔 / mask 빈 프레임 / interp 앞뒤 보간


def gap_frames(p, xy, mask, gap):
    """놓친 gap개 프레임을 채울 (관절, 보임) 목록."""
    if KEEP_TIME == "mask":
        return [(np.zeros((17, 2)), np.zeros(17, bool))] * gap
    xy0, mask0 = p["buffer"][-1]
    return [(xy0 + (xy - xy0) * k / (gap + 1), mask0 & mask) for k in range(1, gap + 1)]


def keep_time(p, xy, mask, frame_no):
    """놓친 프레임만큼 1초 버퍼를 채워 동작이 실제보다 빨라 보이지 않게 한다."""
    gap = frame_no - p["last"] - 1
    if KEEP_TIME != "0" and p["buffer"] and gap > 0:
        p["buffer"].extend(gap_frames(p, xy, mask, min(gap, p["buffer"].maxlen)))


def new_person(fps):
    return {**base_person(), "buffer": deque(maxlen=frames_needed(fps)), "probs": [], "raw": [],
            "shown": [], "run": 0, "fall_run": 0, "event": None, "alarm": new_alarm()}


def step_time(p, probs, fps):
    p["probs"].append(probs)
    p["fall_run"] = p["fall_run"] + 1 if int(probs.argmax()) == 1 else 0
    p["run"] = p["run"] + 1 if is_down(probs, p["fall_run"], fps) else 0
    started = step_alarm(p["alarm"], p["run"], p["probs"], fps)
    p["event"] = p["alarm"]["event"]
    return started


def update_person(p, xy, conf, model, fps, device, decide_at=None, frame_no=0):
    mask = conf >= KPT_CONF
    keep_time(p, xy, mask, frame_no)
    p["buffer"].append((xy, mask))
    p["last"] = frame_no
    probs = class_probs(model, p["buffer"], fps, device)
    by_gru = probs is not None
    if not by_gru:
        probs = judge_parts(p, xy, mask, fps, frame_no)      # 관절이 모자랄 때: 부위 규칙 (RESULTS 41)
    blind = step_info(p, probs is not None, fps)
    if probs is None:
        p["shown"].append(None)
        return blind or (step_time(p, NORMAL, fps) if FILL_GAPS else None)
    started = step_time(p, probs, fps)
    p["raw"].append(int(probs.argmax()))
    p["shown"].append(shown_state(p["raw"]))
    if by_gru:
        remember(p, xy, mask, p["shown"][-1], frame_no)
    return started


def tick_missing(people, active, fps):
    """이번 프레임에 안 보인 사람: 시간 기록에 normal 한 줄 (FILL_GAPS일 때). 새로 시작된 경보를 돌려준다."""
    if not FILL_GAPS:
        return [ev for ev in (step_info(p, False, fps) for pid, p in people.items() if pid not in active) if ev]
    started = [step_time(p, NORMAL, fps) for pid, p in people.items() if pid not in active]
    return [ev for ev in started if ev]


def worst_event(people):
    events = {p["event"] for p in people.values()}
    return "fall" if "fall" in events else ("floor" if "floor" in events else None)


# --- 회전 재검출 상태 제한 (실험 B, ROT_STATE=1): 넘어지던 사람만 다시 찾는다 ---
ROT_STATE = os.environ.get("ROT_STATE", "1") == "1"   # 기본 켬 (RESULTS 19)


def is_falling(p):
    """직전 화면 상태가 NORMAL이 아니면(FALLING/DOWN) True."""
    s = p["shown"][-1] if len(p["shown"]) else None
    return s is not None and s != 0
