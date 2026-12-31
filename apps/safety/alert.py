"""지금 알려야 할 경보 하나를 고른다: 라즈베리 파이 경보 화면이 1초마다 묻는다 (/api/alert)."""
from datetime import datetime, timedelta

from apps.safety import db

STARTED = datetime.now()  # 앱을 켜기 전의 옛 경보는 보여 주지 않는다
FLOOR_MIN = 10           # '확인 필요'는 이 시간이 지나면 화면에서 내린다. 긴급은 누가 확인할 때까지 계속 (기록은 모두 남음)
RECOVERED_SEC = 30       # 일어난 뒤 '일어남'을 보여 주는 시간
RANK = {"urgent": 2, "fall": 2, "floor": 1}


def age(text, now):
    return now - datetime.fromisoformat(text)


def waiting(alarms, now):
    """앱을 켠 뒤 울렸고, 아직 확인하지 않았고, 일어나지도 않은 경보."""
    return [a for a in alarms if not a["ack_at"] and not a["recovered_at"] and datetime.fromisoformat(a["time"]) >= STARTED.replace(microsecond=0)
            and (a["level"] != "floor" or age(a["time"], now) <= timedelta(minutes=FLOOR_MIN))]


def just_recovered(alarms, now):
    return [a for a in alarms if not a["ack_at"] and a["recovered_at"] and age(a["recovered_at"], now) <= timedelta(seconds=RECOVERED_SEC)]


def pick(alarms, now):
    """(단계, 경보). 단계 = 경보 등급 / recovered / None. 급한 것 먼저, 같으면 최근 것."""
    open_ = waiting(alarms, now)
    if open_:
        best = max(open_, key=lambda a: (RANK[a["level"]], a["id"]))
        return best["level"], best
    done = just_recovered(alarms, now)
    return ("recovered", max(done, key=lambda a: a["id"])) if done else (None, None)


def current(status):
    """화면에 보낼 값. 분석이 꺼졌거나 카메라가 끊겼으면 '정상'이라고 하지 않는다."""
    level, alarm = pick(db.list_alarms(), datetime.now())
    if level is None:
        level = "off" if not status["running"] else "trouble" if status["error"] else "ok"
    keys = ("id", "time", "source", "person")
    return {"level": level, "error": status["error"], "alarm": {k: alarm[k] for k in keys} if alarm else None}
