"""바닥 체류 시간 재기 (v1 확정 기준, RESULTS 50): GRU와 따로, 관절 위치만으로 '낮아진 채 못 일어남'을 센다.
낮아진 뒤 CHECK_SEC → 확인 필요(floor), URGENT_SEC → 긴급(urgent), UP_SEC 동안 서 있으면 → 회복(up).
낮아진 뒤 안 보이거나 자세를 모르면 시간을 계속 센다. 단, LEAVE_SEC 이상 서 있다가 안 보이면 걸어 나간 것으로 본다."""
import numpy as np

CHECK_SEC, URGENT_SEC, UP_SEC, LEAVE_SEC = 2.0, 10.0, 3.0, 1.0
LOW, VERY_LOW = 0.7, 0.5                              # 서 있을 때 세로 길이에 대한 비율
REF_SEC = 5.0                                         # 서 있는 키는 최근 5초 안에서 (낮아진 동안에는 바꾸지 않음)
SHOULDER, HIP, MIN_SEEN = [5, 6], [11, 12], 5
RULES = ("A", "B", "C")                               # A 키만 / B 키 + 몸통이 기울어짐 / C B 또는 키가 아주 낮음


def new_down():
    return {"tall": [], "low": 0.0, "up": 0.0, "sent": None}


def torso_upright(xy, mask):
    """몸통이 45도보다 서 있는지. 어깨나 골반이 안 보이면 None."""
    if not mask[SHOULDER].any() or not mask[HIP].any():
        return None
    s, h = (xy[j][mask[j]].mean(0) for j in (SHOULDER, HIP))
    return bool(h[1] - s[1] > abs(h[0] - s[0]))


def stand_height(d, now):
    """최근 REF_SEC 동안 서 있던 세로 길이 (90%). 기록이 없으면 None."""
    d["tall"] = [(t, v) for t, v in d["tall"] if now - t <= REF_SEC] if d["low"] == 0 else d["tall"]
    return float(np.percentile([v for _, v in d["tall"]], 90)) if d["tall"] else None


def posture(d, xy, mask, now, rule):
    """'low' / 'up' / None(모름)"""
    upright = torso_upright(xy, mask)
    if upright is None or mask.sum() < MIN_SEEN:
        return None
    size, ref = float(np.ptp(xy[mask, 1])), stand_height(d, now)
    if ref is None:
        state = "up" if upright else "low"
    else:
        short = size <= LOW * ref
        state = "low" if short and (rule == "A" or not upright or (rule == "C" and size <= VERY_LOW * ref)) else "up"
    if state == "up" and upright and d["low"] == 0:
        d["tall"].append((now, size))
    return state


def step_down(d, state, dt):
    """프레임마다 한 번. 새로 생긴 알림('floor' / 'urgent' / 'up')이나 None."""
    if state is None and d["up"] >= LEAVE_SEC:
        state = "up"
    if state == "up":
        d["up"] += dt
        if d["low"] and d["up"] >= UP_SEC:
            sent = d["sent"]
            d.update(low=0.0, up=0.0, sent=None)
            return "up" if sent else None
    elif state == "low":
        d["up"] = 0.0
    if state != "low" and not d["low"]:
        return None
    d["low"] += dt
    if d["low"] >= URGENT_SEC and d["sent"] != "urgent":
        d["sent"] = "urgent"
        return "urgent"
    if d["low"] >= CHECK_SEC and d["sent"] is None:
        d["sent"] = "floor"
        return "floor"
    return None
