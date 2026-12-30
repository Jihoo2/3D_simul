"""못 일어나는 사람 지켜보기 (v1 확정 기준, RESULTS 50): 사람마다 '낮아진 채 지난 시간'을 재고 긴급·회복을 알린다.
추적 기록은 2초 뒤 지워지므로, 낮아진 채 안 보이게 된 사람은 lost에 따로 두고 시간을 계속 센다."""
import numpy as np

from fallguard.down import new_down, posture, step_down
from sim3d.track import FORGET_SEC, box_center, box_diag

LOST_MAX_SEC = 60.0      # 긴급을 알린 뒤에도 안 보이면 이 시간이 지나 목록에서 뺀다
NEAR = 1.0               # 마지막 박스 대각선 길이 안에 새 사람이 나타나면 같은 사람으로 본다


def is_near(p, q):
    return np.linalg.norm(box_center(p["box"]) - box_center(q["box"])) <= NEAR * box_diag(q["box"])


def take_over(p, q):
    """같은 사람이 두 번호로 잡혔다가 하나가 사라진 경우: 더 오래된 시간과 경보 기록을 남은 쪽으로 옮긴다."""
    if q["down"]["low"] > p["down"]["low"]:
        p["down"] = q["down"]
    p["alarm_ids"] = q.get("alarm_ids", []) + p.get("alarm_ids", [])
    p["urgent_id"] = p.get("urgent_id") or q.get("urgent_id")


class FloorWatch:
    def __init__(self):
        self.lost, self.now = [], None

    def step(self, people, seen, now):
        """한 프레임. seen = {pid: (관절, 보임)}. 새로 생긴 [(알림, 사람)] ('urgent' / 'check' / 'up')을 낸다."""
        dt = 0.0 if self.now is None else min(max(now - self.now, 0.0), 1.0)
        self.now = now
        for pid, p in people.items():
            if "down" not in p:
                self.start(p)
        events = [(self.advance(p, seen.get(pid), now, dt), p) for pid, p in people.items()]
        events += [(self.advance(p, None, now, dt), p) for p in self.lost]
        self.lost = [p for p in self.lost if p["down"]["low"] and p["down"]["low"] < LOST_MAX_SEC]
        return [(ev, p) for ev, p in events if ev in ("urgent", "check", "up")]

    def start(self, p):
        """새 사람: 근처에서 누운 채 사라진 사람이 있으면 그 시간과 경보 기록을 이어받는다."""
        near = [q for q in self.lost if is_near(p, q)]
        if near:
            q = near[0]
            self.lost = [x for x in self.lost if x is not q]
            p["down"], p["alarm_ids"], p["urgent_id"] = q["down"], q.get("alarm_ids", []), q.get("urgent_id")
        else:
            p["down"] = new_down()

    def advance(self, p, seen, now, dt):
        state = posture(p["down"], *seen, now) if seen else None
        return step_down(p["down"], state, dt)

    def keep_lost(self, people, frame_no, fps):
        """추적 기록이 지워지기 직전에, 낮아진 채 안 보이는 사람을 옮겨 둔다 (forget_old 바로 앞에서 부름)."""
        limit = round(FORGET_SEC * fps)
        for q in [p for p in people.values() if frame_no - p["last"] > limit and p.get("down", {}).get("low")]:
            same = next((p for p in people.values() if p["last"] == frame_no and p.get("down", {}).get("low") and is_near(p, q)), None)
            if same:                                 # 근처에 지금 보이는 낮은 자세의 사람이 있으면 같은 사람
                take_over(same, q)
            else:
                self.lost.append(q)

    def urgent_now(self, people):
        return any(p.get("down", {}).get("sent") == "urgent" for p in [*people.values(), *self.lost])
