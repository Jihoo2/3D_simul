"""바닥 체류 시간 재기 (v1 확정 기준, RESULTS 50): GRU와 따로, 관절 위치만으로 '낮아진 채 못 일어남'을 센다.
낮아진 뒤 CHECK_SEC → 확인 필요(floor), URGENT_SEC → 누운 근거가 있으면 긴급(urgent) 없으면 확인 필요(check, RESULTS 51), UP_SEC 동안 서 있으면 → 회복(up).
낮아진 뒤 안 보이거나 자세를 모르면 시간을 계속 센다. 단, LEAVE_SEC 이상 서 있다가 안 보이면 걸어 나간 것으로 본다."""
import numpy as np

CHECK_SEC, URGENT_SEC, LEAVE_SEC = 2.0, 10.0, 1.0
MODE = "V"                                            # 서 있는 동안: old 계속 셈 / P 세지 않고 3초면 회복 / Q 세지 않고 1초면 회복 / S 똑바로 선 모습이 1초면 회복 (RESULTS 53) / V 지금 (RESULTS 56)
# U·V (RESULTS 56): S와 같고, 몸이 또렷이 보인 프레임(관절 CLEAR개 이상)만 누운 근거로 쓴다. V는 또렷이 본 시간이 SURE_SEC도 안 되는 사람이 사라지면 잊는다
UP_SEC = {"old": 3.0, "P": 3.0, "Q": 1.0, "S": 3.0, "U": 3.0, "V": 3.0}
CLEAR, SURE_SEC, BLIND_SEC = 9, 1.0, 1.0              # 또렷이 보임 = GRU가 판단하는 기준과 같은 관절 수 / 사람으로 믿을 시간 / 사라졌다고 볼 시간
TALL, TALL_SEC = 0.85, 1.0                            # S: 선 모양이고 키가 서 있을 때의 85% 이상이면 똑바로 선 것
LYING_SHARE = 0.2                                     # 낮아진 동안 기울었거나 아주 낮은 프레임이 이 비율 이상이면 누운 근거
LOW, VERY_LOW = 0.7, 0.5                              # 서 있을 때 세로 길이에 대한 비율
REF_MAX_SEC = 60.0                                    # 이보다 오래된 키는 쓰지 않음
REF_SEC = 5.0                                         # 서 있는 키는 최근 5초 안에서 (낮아진 동안에는 바꾸지 않음)
SHOULDER, HIP, ANKLE, MIN_SEEN = [5, 6], [11, 12], [15, 16], 5
LEG_MAX = 2.5
LEG = 1.2                                             # 골반~발목이 어깨~골반의 이 배 이상이면 선 모양
RULE = "A"                                            # 앱이 쓰는 규칙 (RESULTS 50)
# F·G (RESULTS 52): 서 있는 키를 '선 모양'인 프레임에서만 잰다. 기준 키가 없을 때 F는 앉은 모양이면 낮음, G는 서 있음으로 본다
RULES = ("A", "D", "E")                               # A 키만 / D A에서 선 모양은 뺌 / E D에서 발목이 안 보이는 선 몸통은 모름 (B·C는 탈락)


def new_down():
    return {"tall": [], "low": 0.0, "up": 0.0, "sent": None, "std": [], "tall_now": False, "tall_sec": 0.0, "seen": 0, "tilt": 0, "flat": 0,
            "now": (False, False, False), "sure": 0.0, "blind": 0.0}


def torso_upright(xy, mask):
    """몸통이 45도보다 서 있는지. 어깨나 골반이 안 보이면 None."""
    if not mask[SHOULDER].any() or not mask[HIP].any():
        return None
    s, h = (xy[j][mask[j]].mean(0) for j in (SHOULDER, HIP))
    return bool(h[1] - s[1] > abs(h[0] - s[0]))


def standing_shape(xy, mask):
    """멀어져 작아졌을 뿐 서 있는 모양인지. 발목이 안 보이면 None."""
    if not mask[ANKLE].any():
        return None
    s, h, a = (xy[j][mask[j], 1].mean() for j in (SHOULDER, HIP, ANKLE))
    return bool(a - h >= LEG * (h - s))


def tall_shape(xy, mask):
    """기준 키를 재도 되는 선 모양: 다리가 몸통의 LEG~LEG_MAX배 (허리를 숙이면 몸통이 짧아져 이 배를 넘음)."""
    if not standing_shape(xy, mask):
        return False
    s, h, a = (xy[j][mask[j], 1].mean() for j in (SHOULDER, HIP, ANKLE))
    return bool(a - h <= LEG_MAX * (h - s))


def stand_height(d, now, rule=RULE):
    """서 있는 키. H는 A와 G의 기준 키 중 큰 쪽 (A가 잡던 것은 그대로 잡는다)."""
    if rule != "H":
        return one_height(d, "tall", now, rule)
    both = [v for v in (one_height(d, "tall", now, "A"), one_height(d, "std", now, "G")) if v is not None]
    return max(both) if both else None


def one_height(d, key, now, rule):
    """최근 REF_SEC 동안 서 있던 세로 길이 (90%). 기록이 없으면 None."""
    if d["low"] == 0 and d[key]:
        end = d[key][-1][0] if rule in "FG" else now          # F·G: 마지막으로 서 있던 때부터 거꾸로 REF_SEC
        d[key] = [(t, v) for t, v in d[key] if end - t <= REF_SEC and now - t <= REF_MAX_SEC]
    return float(np.percentile([v for _, v in d[key]], 90)) if d[key] else None


def posture(d, xy, mask, now, rule=RULE):
    """'low' / 'up' / None(모름)"""
    upright = torso_upright(xy, mask)
    if upright is None or mask.sum() < MIN_SEEN:
        return None
    size, ref = float(np.ptp(xy[mask, 1])), stand_height(d, now, rule)
    shape = standing_shape(xy, mask) if upright else False
    if ref is None:
        state = "up" if upright and not (rule == "F" and shape is False) else "low"
    else:
        short = size <= LOW * ref
        state = "low" if short and (rule in "ADEFGH" or not upright or (rule == "C" and size <= VERY_LOW * ref)) else "up"
        if state == "low" and rule in "DE" and upright and size > VERY_LOW * ref:
            shape = standing_shape(xy, mask)
            state = "up" if shape else None if shape is None and rule == "E" else "low"
    if state == "up" and upright and d["low"] == 0 and (rule not in "FG" or tall_shape(xy, mask)):
        d["tall"].append((now, size))
        if rule == "H" and tall_shape(xy, mask):
            d["std"].append((now, size))
    d["tall_now"] = bool(state == "up" and ref is not None and size >= TALL * ref and tall_shape(xy, mask))
    d["now"] = (bool(mask.sum() >= CLEAR), not upright, ref is not None and size <= VERY_LOW * ref)   # 이번 프레임: 또렷함, 기울음, 아주 낮음
    return state


def count_evidence(d, state, dt, mode):
    """누운 근거와 사람이 또렷이 보인 시간을 더한다. U·V는 또렷한 프레임만 근거로 쓴다."""
    clear, tilted, flat = d["now"]
    d["blind"] = 0.0 if state else d["blind"] + dt
    if state and clear:
        d["sure"] += dt
    if state == "low" and (clear or mode not in "UV"):
        d["seen"] += 1
        d["tilt"] += tilted
        d["flat"] += flat


def forget_ghost(d):
    """또렷이 본 적이 거의 없는데 사라짐 (유리창에 비친 것, 화면 끝에 스친 팔 등) → 세던 시간을 지운다."""
    if d["sure"] < SURE_SEC and d["blind"] >= BLIND_SEC:
        d.update(low=0.0, up=0.0, sent=None, seen=0, tilt=0, flat=0)


def looks_lying(d):
    """낮아진 동안 몸통이 기울었거나 키가 아주 낮았는지"""
    return max(d["tilt"], d["flat"]) >= LYING_SHARE * max(d["seen"], 1)


def step_down(d, state, dt, mode=MODE):
    """프레임마다 한 번. 새로 생긴 알림('floor' / 'check' / 'urgent' / 'up')이나 None. check 뒤에 누운 근거가 생기면 urgent로 올린다."""
    count_evidence(d, state, dt, mode)
    if mode == "V":
        forget_ghost(d)
    d["tall_sec"] = d["tall_sec"] + dt if state == "up" and d["tall_now"] else 0.0
    if state is None and d["up"] >= LEAVE_SEC:
        state = "up"
    if state == "up":
        d["up"] += dt
        if d["low"] and (d["up"] >= UP_SEC[mode] or mode in "SUV" and d["tall_sec"] >= TALL_SEC):
            sent = d["sent"]
            d.update(low=0.0, up=0.0, sent=None, seen=0, tilt=0, flat=0)
            return "up" if sent else None
        if mode in "PQ" or mode in "SUV" and d["tall_now"]:   # 서 있는 동안에는 시간을 세지도, 알리지도 않는다
            return None
    elif state == "low":
        d["up"] = 0.0
    if state != "low" and not d["low"]:
        return None
    d["low"] += dt
    if d["low"] >= URGENT_SEC and d["sent"] != "urgent":
        level = "urgent" if looks_lying(d) else "check"
        started = level if level != d["sent"] else None
        d["sent"] = level
        return started
    if d["low"] >= CHECK_SEC and d["sent"] is None:
        d["sent"] = "floor"
        return "floor"
    return None
