"""제외 구역: 유리창·거울·포스터처럼 사람이 아닌 것이 잡히는 곳을 입력(카메라)마다 정해 둔다 (RESULTS 56).
좌표는 화면 크기에 대한 비율(0~1) [왼쪽, 위, 오른쪽, 아래]. 몸이 거의 다 구역 안에 있을 때만 무시하므로, 창문 앞에 선 사람은 그대로 잡는다."""
import json

from apps.safety.config import DATA_DIR

INSIDE = 0.9        # 사람 박스의 이만큼이 구역 안이면 무시
MIN_SIZE, MAX_ZONES = 0.01, 20
PATH = DATA_DIR / "zones.json"
cache = {}


def load(label):
    if not cache and PATH.exists():
        cache.update(json.loads(PATH.read_text(encoding="utf-8")))
    return cache.get(label, [])


def save(label, zones):
    load(label)
    cache[label] = zones
    PATH.write_text(json.dumps(cache, ensure_ascii=False), encoding="utf-8")


def check(zones):
    """잘못된 값이면 ValueError."""
    if len(zones) > MAX_ZONES:
        raise ValueError(f"제외 구역은 {MAX_ZONES}개까지예요")
    for z in zones:
        if len(z) != 4 or not all(0 <= v <= 1 for v in z) or z[2] - z[0] < MIN_SIZE or z[3] - z[1] < MIN_SIZE:
            raise ValueError("제외 구역은 [왼쪽, 위, 오른쪽, 아래] 비율(0~1)이고 너무 작으면 안 돼요")


def share_inside(box, zone, w, h):
    """사람 박스 중 구역 안에 있는 넓이의 비율."""
    x1, y1, x2, y2 = zone[0] * w, zone[1] * h, zone[2] * w, zone[3] * h
    over = max(0.0, min(box[2], x2) - max(box[0], x1)) * max(0.0, min(box[3], y2) - max(box[1], y1))
    return over / max((box[2] - box[0]) * (box[3] - box[1]), 1e-6)


def outside(found, label, w, h):
    """제외 구역 안의 검출을 뺀 목록. found = [(번호, 박스, ...)]"""
    zones = load(label)
    return [f for f in found if not any(share_inside(f[1], z, w, h) >= INSIDE for z in zones)] if zones else found
