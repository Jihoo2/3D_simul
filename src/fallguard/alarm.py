"""2단계 경보: 바닥 상태가 0.75초 이어지면 판정을 예약하고, 바닥 도착 0.5초 전 ~ 1초 후의 확률로
낙상(fall) / 바닥 체류(floor)를 정한다. 평가(replay_events)와 앱(step_alarm)이 같은 함수를 쓴다."""
import numpy as np

ALARM_SEC, PRE_SEC, POST_SEC, ALPHA = 0.75, 0.5, 1.0, 0.5
DISPLAY_WIN = 9
FALL_MAX_SEC = 0.0   # falling이 이보다 길면 이미 바닥으로 본다 (0=끔, RESULTS 10)


def alarm_frames(fps):
    return max(1, round(ALARM_SEC * fps))


def post_frames(fps):
    return round(POST_SEC * fps)


def is_down(probs, fall_run=0, fps=30):
    if probs is None:
        return False
    cls = int(probs.argmax())
    stuck = FALL_MAX_SEC > 0 and fall_run > round(FALL_MAX_SEC * fps)
    return cls in (2, 3) or (cls == 1 and stuck)


def judge_scores(prob_hist, start, fps):
    """판정 근거: 바닥 도착 0.5초 전 ~ 1초 후의 (넘어짐 = falling+fallen 합, 바닥 = floor 합)."""
    seg = np.array(prob_hist[max(0, start - round(PRE_SEC * fps)):start + post_frames(fps)])
    return float(seg[:, 1].sum() + seg[:, 2].sum()), float(seg[:, 3].sum())


def judge(prob_hist, start, fps):
    fall, floor = judge_scores(prob_hist, start, fps)
    return "fall" if fall >= ALPHA * floor else "floor"


def new_alarm():
    return {"event": None, "pending": [], "last": None}


def step_alarm(a, run_len, hist, fps):
    """한 프레임 진행. 바닥 0.75초 → 판정 예약, 도착 1초 뒤 → 판정(그 사이 일어나도 실행). 새로 시작된 경보를 돌려준다."""
    now = len(hist)
    if run_len == 0 and not a["pending"]:
        a["event"] = None
    if run_len == alarm_frames(fps):
        a["pending"].append(now - run_len)
    started = None
    for s in [s for s in a["pending"] if now - s >= post_frames(fps)]:
        a["pending"].remove(s)
        ev = judge(hist, s, fps)
        a["last"] = {"start": s, "scores": judge_scores(hist, s, fps)}
        started = ev if ev != a["event"] else started
        a["event"] = ev
    return started


def flush_alarm(a, hist, fps):
    """영상이 끝났을 때 남은 예약을 판정한다."""
    out = []
    for s in a["pending"]:
        ev = judge(hist, s, fps)
        a["last"] = {"start": s, "scores": judge_scores(hist, s, fps)}
        if ev != a["event"]:
            out.append(ev)
        a["event"] = ev
    a["pending"] = []
    return out


def replay_events(probs, fps):
    """프레임별 확률을 앱과 같은 함수·순서로 흘려 보내 시작된 경보를 모은다 (평가용)."""
    a, hist, run_len, fall_run, started = new_alarm(), [], 0, 0, []
    for p in probs:
        hist.append(p)
        fall_run = fall_run + 1 if int(p.argmax()) == 1 else 0
        run_len = run_len + 1 if is_down(p, fall_run, fps) else 0
        ev = step_alarm(a, run_len, hist, fps)
        if ev:
            started.append(ev)
    return started + flush_alarm(a, hist, fps)


def shown_state(history):
    recent = [s for s in history[-DISPLAY_WIN:] if s is not None]
    return max(set(recent), key=recent.count) if recent else None
