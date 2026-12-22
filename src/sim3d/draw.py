"""공통 그리기: 사람 박스·뼈대, 고해상도 변환 표시. 색은 앱이 정해서 넘긴다. (공통 엔진)"""
import cv2

SKELETON = [(0, 1), (0, 2), (1, 3), (2, 4), (5, 6), (5, 7), (7, 9), (6, 8), (8, 10),
            (5, 11), (6, 12), (11, 12), (11, 13), (13, 15), (12, 14), (14, 16)]


def draw_skeleton(frame, box, xy, mask, color):
    x1, y1, x2, y2 = box.astype(int)
    cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
    for a, b in SKELETON:
        if mask[a] and mask[b]:
            cv2.line(frame, tuple(xy[a].astype(int)), tuple(xy[b].astype(int)), color, 2)
    for (x, y), m in zip(xy, mask):
        if m:
            cv2.circle(frame, (int(x), int(y)), 3, (255, 255, 255), -1)


def draw_sr_badge(frame, sr_name):
    text = f"SR {sr_name}"
    x = frame.shape[1] - 10 - cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)[0][0]
    cv2.putText(frame, text, (x, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 3)
    cv2.putText(frame, text, (x, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 0), 1)
