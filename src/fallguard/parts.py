"""관절이 모자라 GRU가 판단을 미룰 때 쓰는 규칙 (RESULTS 41). 직전에 '넘어지는 중'이었던 사람에게만 적용한다.
1. 부위(PART_RULE=1): 머리·어깨·골반이 서 있을 때의 무릎 높이까지 내려왔으면 넘어진 것으로 센다
2. 정보 부족(INFO_RULE=1): 다리만 보이거나 사라진 채 INFO_SEC가 지나면 바닥 체류(확인 필요)로 알린다"""
import os

import numpy as np

PART_RULE = os.environ.get("PART_RULE", "0") == "1"
INFO_RULE = os.environ.get("INFO_RULE", "0") == "1"
HEAD, SHOULDER, HIP, KNEE, ANKLE = [0, 1, 2, 3, 4], [5, 6], [11, 12], [13, 14], [15, 16]
MIN_PARTS = 2        # 머리·어깨·골반 관절이 이만큼은 보여야 부위로 판단
REF_SEC = 5.0        # 서 있던 모습을 기준으로 쓸 수 있는 시간
FELL_SEC = 1.5       # '직전'의 기준: 넘어지는 중이던 때부터 이 시간 안
INFO_SEC = 1.0       # 이만큼 안 보이면 정보 부족으로 알림


def mean_y(xy, mask, joints):
    seen = [k for k in joints if mask[k]]
    return float(xy[seen, 1].mean()) if seen else None


def standing_marks(xy, mask):
    """서 있는 모습에서 (골반 높이, 무릎 높이) 화면 좌표. 몸통이 서 있지 않거나 관절이 없으면 None."""
    top, hip, knee = (mean_y(xy, mask, j) for j in (SHOULDER, HIP, KNEE))
    if top is None or hip is None:
        return None
    side = abs(xy[SHOULDER, 0][mask[SHOULDER]].mean() - xy[HIP, 0][mask[HIP]].mean())
    if hip - top <= side:                                   # 몸통이 45도보다 누움
        return None
    return hip, knee if knee is not None else hip + 0.9 * (hip - top)


def remember(p, xy, mask, state, frame_no):
    """GRU가 판단한 프레임마다: 정상이면 서 있는 기준을, 아니면 넘어지던 때를 적어 둔다. state = 최근 9프레임의 다수 상태."""
    if state == 0:
        p["fell_at"] = None
        marks = standing_marks(xy, mask)
        if marks:
            p["stand"], p["stand_at"] = marks, frame_no
    elif state is not None:
        p["fell_at"] = frame_no


def fell_recently(p, frame_no, fps):
    return p.get("fell_at") is not None and frame_no - p["fell_at"] <= FELL_SEC * fps


def is_low(p, xy, mask):
    """머리·어깨는 서 있을 때의 무릎 높이, 골반은 골반~무릎의 60%까지 내려왔는지."""
    hip0, knee0 = p["stand"]
    upper, hip = mean_y(xy, mask, HEAD + SHOULDER), mean_y(xy, mask, HIP)
    if upper is not None:
        return upper >= knee0
    return hip >= hip0 + 0.6 * (knee0 - hip0)


def judge_parts(p, xy, mask, fps, frame_no):
    """관절이 모자란 프레임의 확률: 부위로 넘어짐이 확인되면 [0, 0, 넘어짐, 바닥], 아니면 None(판단 보류)."""
    if not PART_RULE or mask[HEAD + SHOULDER + HIP].sum() < MIN_PARTS or not fell_recently(p, frame_no, fps):
        return None
    if p.get("stand") is None or frame_no - p["stand_at"] > REF_SEC * fps or not is_low(p, xy, mask):
        return None
    p["fell_at"] = frame_no                                 # 계속 낮게 보이는 동안 이어진다
    past = np.array(p["probs"][-max(1, round(0.5 * fps)):]).mean(0)   # 넘어짐/바닥의 비율은 직전 GRU 판단을 따른다
    fall, floor = past[1] + past[2], past[3]
    return np.array([0.0, 0.0, fall, floor]) / max(fall + floor, 1e-6)


def step_info(p, judged, fps):
    """프레임마다 한 번. 넘어지던 사람이 판단 없이 INFO_SEC 지나면 'floor'(확인 필요)를 한 번 돌려준다."""
    if judged or p.get("fell_at") is None:
        p["blind"] = 0
        return None
    p["blind"] = p.get("blind", 0) + 1
    if not INFO_RULE or p["blind"] != round(INFO_SEC * fps) or p["alarm"]["event"] is not None:
        return None
    p["alarm"]["event"] = p["event"] = "floor"
    return "floor"
