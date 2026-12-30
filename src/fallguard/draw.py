"""산업안전 상태 표시: 상태별 색·이름, 경보 배너, 상태 띠, 사람 라벨."""
import cv2

from fallguard.hangul import put
from sim3d.draw import draw_skeleton

NAMES = ["NORMAL", "FALLING", "DOWN", "DOWN"]        # 화면·기록으로 보내는 상태 이름 (바꾸지 않음)
KOREAN = {"NORMAL": "정상", "FALLING": "넘어지는 중", "DOWN": "바닥", "WAIT": "대기"}
COLORS = [(80, 200, 80), (0, 165, 255), (60, 60, 230), (0, 140, 255)]
EVENTS = {"urgent": ("URGENT - NOT GETTING UP", (0, 0, 200)), "fall": ("FALL DETECTED", (40, 40, 220)), "floor": ("PERSON ON FLOOR", (0, 140, 255))}
EVENT_KOREAN = {"urgent": "긴급 · 못 일어남", "fall": "긴급 · 낙상", "floor": "확인 필요"}
NEUTRAL, WAIT_COLOR = (200, 200, 200), (160, 160, 160)
TIMELINE_H, TIMELINE_STEP = 14, 2


def state_color(state):
    return COLORS[state] if state is not None else NEUTRAL


def draw_person(frame, box, xy, mask, state):
    draw_skeleton(frame, box, xy, mask, state_color(state))


def draw_status(frame, state, frame_no, run_len):
    text = f"{NAMES[state] if state is not None else 'NO PERSON'}  #{frame_no}  down x{run_len}"
    cv2.putText(frame, text, (10, 58), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 4)
    cv2.putText(frame, text, (10, 58), cv2.FONT_HERSHEY_SIMPLEX, 0.7, state_color(state), 2)


def draw_banner(frame, event, bottom=False):
    text, color = EVENTS[event]
    y = frame.shape[0] - 36 if bottom else 0
    cv2.rectangle(frame, (0, y), (frame.shape[1], y + 36), color, -1)
    put(frame, EVENT_KOREAN[event], text, (10, y + 29), 22, (255, 255, 255), 0)


def draw_timeline(frame, history):
    h, w = frame.shape[:2]
    cv2.rectangle(frame, (0, h - TIMELINE_H), (w, h), (30, 30, 30), -1)
    for i, s in enumerate(history[-(w // TIMELINE_STEP):]):
        color = COLORS[s] if s is not None else (90, 90, 90)
        cv2.rectangle(frame, (i * TIMELINE_STEP, h - TIMELINE_H), ((i + 1) * TIMELINE_STEP, h), color, -1)


def draw_label(frame, box, pid, p):
    state = p["shown"][-1]
    x1, y1 = box[:2].astype(int)
    name, color = ("WAIT", WAIT_COLOR) if state is None else (NAMES[state], COLORS[state])
    event = p["event"]
    korean = f"ID {pid} {KOREAN[name]}" + (f" [{EVENT_KOREAN[event]}]" if event else "")
    english = f"ID {pid} {name}" + (f" [{event.upper()}]" if event else "")
    put(frame, korean, english, (x1, max(y1 - 8, 60)), 18, color)
