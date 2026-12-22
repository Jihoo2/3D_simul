"""사람 추적 기록: ID별 기록 관리, 끊긴 ID 이어 붙이기, 오래 안 보인 사람 잊기. (공통 엔진)
기록은 dict이고 엔진은 label·box·last만 쓴다. 앱은 make_person으로 자기 필드를 덧붙인다."""
import numpy as np

TRACKER = "bytetrack.yaml"
FORGET_SEC = 2.0
STITCH_SEC = 1.0    # 끊긴 지 이 시간 안에
STITCH_DIST = 1.0   # 마지막 박스 대각선 길이 안에서 새 ID가 나타나면 같은 사람으로 이어 붙인다


def base_person():
    return {"label": None, "box": None, "last": 0}


def box_center(box):
    return np.array([(box[0] + box[2]) / 2, (box[1] + box[3]) / 2])


def box_diag(box):
    return float(np.hypot(box[2] - box[0], box[3] - box[1]))


def find_lost(people, box, frame_no, fps, active):
    limit, best, best_d = round(STITCH_SEC * fps), None, None
    for pid, p in people.items():
        if pid in active or p["box"] is None or not 0 < frame_no - p["last"] <= limit:
            continue
        d = float(np.linalg.norm(box_center(box) - box_center(p["box"])))
        if d <= STITCH_DIST * box_diag(p["box"]) and (best_d is None or d < best_d):
            best, best_d = pid, d
    return best


def get_person(people, pid, box, frame_no, fps, active, make_person):
    if pid in people:
        return people[pid]
    old = find_lost(people, box, frame_no, fps, active)
    if old is not None:
        print(f"[stitch] 프레임 {frame_no}: ID {pid} → 기존 ID {people[old]['label']}로 이어 붙임")
        people[pid] = people.pop(old)
    else:
        people[pid] = make_person()
        people[pid]["label"] = pid
    return people[pid]


def forget_old(people, frame_no, fps):
    limit = round(FORGET_SEC * fps)
    for pid in [k for k, v in people.items() if frame_no - v["last"] > limit]:
        del people[pid]


def lost_pid(people, frame_no, fps, sec=2.0):
    """최근 sec초 안에 보였다가 지금 안 보이는 사람 중 가장 최근 사람의 ID. 없으면 None."""
    cands = [(p["last"], pid) for pid, p in people.items()
             if p["box"] is not None and 0 < frame_no - p["last"] <= sec * fps]
    return max(cands)[1] if cands else None
