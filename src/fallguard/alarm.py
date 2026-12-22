"""2단계 경보: 바닥 상태가 0.75초 이어지면, 도착 0.5초 전 ~ 1초 후의 확률로 낙상 / 바닥 체류를 가른다."""
import numpy as np

ALARM_SEC, PRE_SEC, POST_SEC, ALPHA = 0.75, 0.5, 1.0, 0.5
DISPLAY_WIN = 9
FALL_MAX_SEC = 0.0   # falling이 이보다 길면 이미 바닥으로 본다 (0=끔, RESULTS 10)


def is_down(probs, fall_run=0, fps=30):
    if probs is None:
        return False
    cls = int(probs.argmax())
    stuck = FALL_MAX_SEC > 0 and fall_run > round(FALL_MAX_SEC * fps)
    return cls in (2, 3) or (cls == 1 and stuck)


def judge(prob_hist, start, fps):
    seg = np.array(prob_hist[max(0, start - round(PRE_SEC * fps)):])
    return "fall" if seg[:, 1].sum() + seg[:, 2].sum() >= ALPHA * seg[:, 3].sum() else "floor"


def update_event(event, run_len, prob_hist, fps, decide_at):
    if run_len == 0:
        return None
    if run_len == decide_at:
        return judge(prob_hist, len(prob_hist) - run_len, fps)
    return event


def shown_state(history):
    recent = [s for s in history[-DISPLAY_WIN:] if s is not None]
    return max(set(recent), key=recent.count) if recent else None
